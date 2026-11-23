//! Tolerant Multi-Chain FASTA & Raw-Sequence Parser (`pvault_query::service::audit::fasta_input`).

use super::diagnostics::AuditDiagnosticCode;
use super::dto::{ConstructAuditReportDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus,
};
use pvault_core::types::Residue;
use pvault_query::colabfold::{ParsedFastaChain, sanitize_glued_sv_suffix};

/// Maximum number of polypeptide chains supported in a single Construct Audit request (`16`).
pub const MAX_AUDIT_CHAINS: usize = 16;

/// Maximum total amino-acid residues supported across all chains in a single Construct Audit request (`16,384`).
pub const MAX_AUDIT_RESIDUES: usize = 16_384;

/// Parsed multi-chain FASTA / raw amino-acid result alongside non-fatal input validation diagnostics.
#[derive(Clone, Debug)]
pub struct TolerantParsedChains {
    pub chains: Vec<ParsedFastaChain>,
    pub diagnostics: Vec<ConstructDiagnosticItemDto>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AuditInputSyntax {
    Fasta,
    RawColonDelimited,
}

struct RawAuditChainRecord {
    syntax: AuditInputSyntax,
    header: String,
    raw_header: String,
    raw_seq: String,
}

/// Tolerantly parses one or more FASTA records (or `:`-separated raw amino-acid chains) up to
/// [`MAX_AUDIT_CHAINS`] and [`MAX_AUDIT_RESIDUES`], stripping non-IUPAC formatting
/// characters while recording structured validation diagnostics.
#[must_use]
pub fn parse_audit_chains_tolerant(raw_q: &str) -> TolerantParsedChains {
    let normalized = pvault_core::epistasis::unescape_literal_whitespace(raw_q);
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return TolerantParsedChains {
            chains: Vec::new(),
            diagnostics: vec![
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Error,
                    ConstructDiagnosticCategory::InputValidation,
                    AuditDiagnosticCode::EmptySequence,
                    "No amino acid sequence provided for construct audit.".to_owned(),
                )
                .with_remediation(
                    "Paste one or more protein sequences in FASTA or raw amino acid format.",
                ),
            ],
        };
    }

    let raw_records = extract_raw_audit_records(trimmed);
    let raw_chain_count = raw_records.len();
    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut diagnostics = Vec::new();
    let mut total_residues = 0usize;
    let mut residue_budget_truncated = false;

    for (idx, record) in raw_records.into_iter().take(MAX_AUDIT_CHAINS).enumerate() {
        let rem = MAX_AUDIT_RESIDUES.saturating_sub(total_residues);
        if rem == 0 {
            if record
                .raw_seq
                .bytes()
                .any(|b| Residue::from_ascii(b).is_some())
            {
                residue_budget_truncated = true;
            }
            break;
        }
        let next_chain_id = u32::try_from(chains.len() + 1).unwrap_or(1);
        let Some(mut residues) =
            parse_single_audit_chain_record(idx, next_chain_id, &record, &mut diagnostics)
        else {
            continue;
        };
        if residues.len() > rem {
            residues.truncate(rem);
            residue_budget_truncated = true;
        }
        total_residues += residues.len();
        chains.push(ParsedFastaChain {
            chain_id: u16::try_from(chains.len()).unwrap_or(0),
            header: record.header,
            raw_header: record.raw_header,
            residues,
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        });
    }

    append_truncation_and_duplicate_diagnostics(
        raw_chain_count,
        residue_budget_truncated,
        &chains,
        &mut diagnostics,
    );

    TolerantParsedChains {
        chains,
        diagnostics,
    }
}

fn append_truncation_and_duplicate_diagnostics(
    raw_chain_count: usize,
    residue_budget_truncated: bool,
    chains: &[ParsedFastaChain],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if raw_chain_count > MAX_AUDIT_CHAINS || residue_budget_truncated {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                AuditDiagnosticCode::AuditInputTruncatedWarn,
                format!(
                    "Audit input exceeded ceiling ({raw_chain_count} chain(s) submitted; capped at {MAX_AUDIT_CHAINS} chains and {MAX_AUDIT_RESIDUES} total aa)."
                ),
            )
            .with_remediation(
                "Split giant hetero-oligomeric assemblies into sub-complexes of <= 16 chains and <= 16,384 aa.",
            ),
        );
    }
    for (j, cj) in chains.iter().enumerate() {
        if let Some((i, ci)) = chains[..j]
            .iter()
            .enumerate()
            .find(|(_, prev)| prev.residues == cj.residues)
        {
            let cj_id = u32::try_from(j + 1).unwrap_or(1);
            let rep_id = i + 1;
            diagnostics.push(ConstructDiagnosticItemDto::for_chain_header(
                Some(cj_id),
                &cj.header,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::DuplicateChainSequence,
                format!(
                    "Chain #{cj_id} ('{}') is sequence-identical to Chain #{rep_id} ('{}'); auditing as homo-oligomeric subunit stoichiometry (monomer diagnostics inherited from Chain #{rep_id}).",
                    cj.header,
                    ci.header
                ),
            ));
        }
    }
}

fn extract_raw_audit_records(trimmed: &str) -> Vec<RawAuditChainRecord> {
    let mut raw_records: Vec<RawAuditChainRecord> = Vec::new();
    if trimmed.trim_start().starts_with('>') {
        let mut cur_hdr: Option<(String, String)> = None;
        let mut cur_seq = String::new();
        for line in trimmed.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some((prev_short, prev_raw)) = cur_hdr.take() {
                    raw_records.push(RawAuditChainRecord {
                        syntax: AuditInputSyntax::Fasta,
                        header: prev_short,
                        raw_header: prev_raw,
                        raw_seq: std::mem::take(&mut cur_seq),
                    });
                }
                let raw_trimmed = sanitize_glued_sv_suffix(hdr.trim());
                let clean = raw_trimmed
                    .split_whitespace()
                    .next()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("101")
                    .to_owned();
                let full_raw = if raw_trimmed.is_empty() {
                    clean.clone()
                } else {
                    raw_trimmed
                };
                cur_hdr = Some((clean, full_raw));
            } else {
                cur_seq.push_str(line);
            }
        }
        if let Some((last_short, last_raw)) = cur_hdr.take() {
            raw_records.push(RawAuditChainRecord {
                syntax: AuditInputSyntax::Fasta,
                header: last_short,
                raw_header: last_raw,
                raw_seq: cur_seq,
            });
        }
    } else {
        for (idx, part) in trimmed.split(':').enumerate() {
            let id = format!("{}", 101 + idx);
            raw_records.push(RawAuditChainRecord {
                syntax: AuditInputSyntax::RawColonDelimited,
                header: id.clone(),
                raw_header: id,
                raw_seq: part.to_owned(),
            });
        }
    }
    raw_records
}

/// Minimum sequence length (`15`) required before applying the information-theoretic nucleotide
/// classifier (`INV-W1A-NT-INFO-1`).
const MIN_NUCLEOTIDE_DETECT_LEN: usize = 15;

/// Minimum canonical amino-acid count required when a chain of length `>= 15` contains ambiguous
/// `X/B/Z/J/O` residues (`INV-W1A-X-GUARD-3LAYER-2`).
const MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS: usize = 15;

struct ParsedChainAnomalyStats {
    invalid_chars: usize,
    fasta_colon_chars: usize,
    gap_chars: usize,
    internal_stop_count: usize,
    first_internal_stop_pos1: Option<u16>,
    internal_stop_samples: [u16; 4],
    internal_stop_sample_len: usize,
    ambiguous_count: usize,
    first_ambiguous_pos1: Option<u16>,
    ambiguous_letter_mask: u8,
    canonical_20_count: usize,
}

impl ParsedChainAnomalyStats {
    fn new() -> Self {
        Self {
            invalid_chars: 0,
            fasta_colon_chars: 0,
            gap_chars: 0,
            internal_stop_count: 0,
            first_internal_stop_pos1: None,
            internal_stop_samples: [0; 4],
            internal_stop_sample_len: 0,
            ambiguous_count: 0,
            first_ambiguous_pos1: None,
            ambiguous_letter_mask: 0,
            canonical_20_count: 0,
        }
    }

    fn record_internal_stops(&mut self, count: usize, pos_1based: u16) {
        if count == 0 {
            return;
        }
        if self.first_internal_stop_pos1.is_none() {
            self.first_internal_stop_pos1 = Some(pos_1based);
        }
        for _ in 0..count {
            if self.internal_stop_sample_len < self.internal_stop_samples.len() {
                self.internal_stop_samples[self.internal_stop_sample_len] = pos_1based;
                self.internal_stop_sample_len += 1;
            }
        }
        self.internal_stop_count += count;
    }

    fn record_ambiguous(&mut self, upper_ascii: u8, pos_1based: u16) {
        let bit = match upper_ascii {
            b'X' => 1u8 << 0,
            b'B' => 1u8 << 1,
            b'Z' => 1u8 << 2,
            b'J' => 1u8 << 3,
            b'O' => 1u8 << 4,
            _ => return,
        };
        if self.first_ambiguous_pos1.is_none() {
            self.first_ambiguous_pos1 = Some(pos_1based);
        }
        self.ambiguous_letter_mask |= bit;
        self.ambiguous_count += 1;
    }

    fn ambiguous_letters_label(&self) -> String {
        const LETTERS: [(u8, char); 5] = [
            (1u8 << 0, 'X'),
            (1u8 << 1, 'B'),
            (1u8 << 2, 'Z'),
            (1u8 << 3, 'J'),
            (1u8 << 4, 'O'),
        ];
        let mut out = String::new();
        for (bit, ch) in LETTERS {
            if (self.ambiguous_letter_mask & bit) != 0 {
                if !out.is_empty() {
                    out.push('/');
                }
                out.push(ch);
            }
        }
        out
    }

    fn internal_stop_positions_label(&self) -> String {
        let mut out = String::new();
        for &pos in &self.internal_stop_samples[..self.internal_stop_sample_len] {
            if !out.is_empty() {
                out.push_str(", ");
            }
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{pos}"));
        }
        if self.internal_stop_count > self.internal_stop_sample_len {
            let extra = self.internal_stop_count - self.internal_stop_sample_len;
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!(" (+{extra} more)"));
        }
        out
    }
}

/// Information-theoretic nucleotide-vs-protein detector (`INV-W1A-NT-INFO-1`).
///
/// Requires ALL five conditions simultaneously:
/// 1. `residues.len() >= 15`.
/// 2. Leading residue is not initiator Methionine `M`.
/// 3. `{A, C, G, T, U, N}` purity is `100%` for `15 <= len < 30` and `>= 98%` for `len >= 30`.
/// 4. 4-state canonical base Shannon entropy (`{A, C, G, T∪U}`) satisfies `H > 1.0` bit
///    (mathematically rejecting all homopolymers `H = 0` and 2-letter repeats `H <= 1.0`).
/// 5. Positive Neyman-Pearson log-likelihood ratio `sum log2(p_NT(x) / p_AA(x)) > 0`
///    against Swiss-Prot / Robinson-Robinson background amino-acid frequencies (`BLOSUM62_BG_PROBS`).
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue counts are bounded by MAX_AUDIT_RESIDUES (16,384) and fit exactly in f64 mantissa"
)]
fn evaluate_nucleotide_like_sequence(residues: &[Residue]) -> Option<(usize, f64, f64)> {
    let len = residues.len();
    if len < MIN_NUCLEOTIDE_DETECT_LEN || residues.first().copied() == Some(Residue::M) {
        return None;
    }
    let mut a_cnt = 0usize;
    let mut c_cnt = 0usize;
    let mut g_cnt = 0usize;
    let mut t_cnt = 0usize;
    let mut u_cnt = 0usize;
    let mut n_cnt = 0usize;
    for &res in residues {
        match res {
            Residue::A => a_cnt += 1,
            Residue::C => c_cnt += 1,
            Residue::G => g_cnt += 1,
            Residue::T => t_cnt += 1,
            Residue::U => u_cnt += 1,
            Residue::N => n_cnt += 1,
            _ => {}
        }
    }
    let nt_count = a_cnt + c_cnt + g_cnt + t_cnt + u_cnt + n_cnt;
    let purity_ok = if len < 30 {
        nt_count == len
    } else {
        nt_count.saturating_mul(100) >= len.saturating_mul(98)
    };
    if !purity_ok {
        return None;
    }

    let canon_counts = [a_cnt, c_cnt, g_cnt, t_cnt + u_cnt];
    let canon_total: usize = canon_counts.iter().sum();
    if canon_total == 0 {
        return None;
    }
    let inv_canon = 1.0 / (canon_total as f64);
    let mut entropy_bits = 0.0f64;
    for cnt in canon_counts {
        if cnt > 0 {
            let p = (cnt as f64) * inv_canon;
            entropy_bits -= p * p.log2();
        }
    }
    if entropy_bits <= 1.0 {
        return None;
    }

    let is_rna = u_cnt > t_cnt;
    let mut llr_bits = 0.0f64;
    for &res in residues {
        let p_nt: f64 = match res {
            Residue::A | Residue::C | Residue::G => 0.2475,
            Residue::T => {
                if is_rna {
                    5e-5
                } else {
                    0.2475
                }
            }
            Residue::U => {
                if is_rna {
                    0.2475
                } else {
                    5e-5
                }
            }
            Residue::N => 0.009,
            _ => 5e-5,
        };
        let p_aa = f64::from(pvault_core::blosum::BLOSUM62_BG_PROBS[res.as_usize()]).max(1e-6);
        llr_bits += (p_nt / p_aa).log2();
    }
    (llr_bits > 0.0).then_some((nt_count, entropy_bits, llr_bits))
}

fn append_parsed_chain_anomaly_diagnostics(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    stats: &ParsedChainAnomalyStats,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    append_parsed_chain_sequence_anomalies(chain_id_1based, hdr, residues, stats, diagnostics);
    append_parsed_chain_formatting_anomalies(chain_id_1based, hdr, stats, diagnostics);
}

fn append_parsed_chain_sequence_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    residues: &[Residue],
    stats: &ParsedChainAnomalyStats,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let residues_len = residues.len();
    if stats.internal_stop_count > 0 {
        let pos_span = stats
            .first_internal_stop_pos1
            .and_then(|p| pvault_core::types::ConstructSpan1::from_raw_1based(p, p));
        let positions = stats.internal_stop_positions_label();
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pos_span,
                AuditDiagnosticCode::InternalStopCodon,
                format!(
                    "Detected {} internal stop codon ('*') in chain '{hdr}' at residue position(s) {positions}; stripped '*' to continue evaluating downstream sequence.",
                    stats.internal_stop_count
                ),
            )
            .with_remediation(
                "Remove internal stop codons (premature translation termination / frameshift) or split multi-ORF inputs into separate chains.",
            ),
        );
    }
    let is_excessively_ambiguous = stats.ambiguous_count.saturating_mul(2) > residues_len
        || (residues_len >= MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS
            && stats.ambiguous_count > 0
            && stats.canonical_20_count < MIN_CANONICAL_RESIDUES_WHEN_AMBIGUOUS);
    if is_excessively_ambiguous {
        let letters = stats.ambiguous_letters_label();
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::AmbiguousResidueSequence,
                format!(
                    "Chain '{hdr}' contains excessive ambiguous IUPAC residues ({}/{residues_len} {letters}; {} canonical amino acid(s)) and cannot be reliably audited for homology or 3D structure.",
                    stats.ambiguous_count, stats.canonical_20_count
                ),
            )
            .with_remediation(
                "Provide a resolved protein sequence with <= 50% ambiguous residues and at least 15 canonical amino acids.",
            ),
        );
    } else if stats.ambiguous_count > 0 {
        let pos_span = stats
            .first_ambiguous_pos1
            .and_then(|p| pvault_core::types::ConstructSpan1::from_raw_1based(p, p));
        let letters = stats.ambiguous_letters_label();
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                pos_span,
                AuditDiagnosticCode::AmbiguousResidueDetected,
                format!(
                    "Detected {} ambiguous IUPAC residue(s) ({letters}) in chain '{hdr}' (first at position {}); preserved in-place for coordinate alignment, which reduces biophysical and homology accuracy.",
                    stats.ambiguous_count,
                    stats.first_ambiguous_pos1.unwrap_or(1)
                ),
            )
            .with_remediation(
                "Resolve ambiguous X/B/Z/J/O residues to canonical amino acids before cloning and expression.",
            ),
        );
    }
    if let Some((nt_count, entropy_bits, llr_bits)) = evaluate_nucleotide_like_sequence(residues) {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(residues_len).unwrap_or(u16::MAX),
                ),
                AuditDiagnosticCode::NucleotideLikeSequence,
                format!(
                    "Chain '{hdr}' appears to be an untranslated DNA/RNA sequence ({nt_count}/{residues_len} A/C/G/T/U/N bases, H = {entropy_bits:.2} bits, NT-vs-AA LLR = +{llr_bits:.1} bits)."
                ),
            )
            .with_remediation(
                "Translate the nucleotide coding sequence (CDS) into protein amino acids before auditing.",
            ),
        );
    }
}

fn append_parsed_chain_formatting_anomalies(
    chain_id_1based: u32,
    hdr: &str,
    stats: &ParsedChainAnomalyStats,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if stats.gap_chars > 0 {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::AlignmentGapsStripped,
                format!(
                    "Stripped {} alignment gap character(s) ('-'/'.') from chain '{hdr}' prior to construct evaluation.",
                    stats.gap_chars
                ),
            ),
        );
    }
    if stats.fasta_colon_chars > 0 {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::FastaColonSeparatorIgnored,
                format!(
                    "Ignored {} ':' character(s) inside FASTA chain '{hdr}'; ':' only splits chains in raw non-FASTA mode, so flanking residues were concatenated into one chain.",
                    stats.fasta_colon_chars
                ),
            )
            .with_remediation(
                "Use separate '>chain' FASTA headers on new lines to submit multiple chains in FASTA mode, or omit '>' headers to use ':'-delimited raw chains.",
            ),
        );
    }
    if stats.invalid_chars > 0 {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                Some(chain_id_1based),
                hdr,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::NonIupacCharactersStripped,
                format!(
                    "Ignored {} non-canonical character(s) in chain '{hdr}'.",
                    stats.invalid_chars
                ),
            )
            .with_remediation("Remove digits or non-IUPAC formatting artifacts."),
        );
    }
}

fn parse_single_audit_chain_record(
    raw_record_idx: usize,
    chain_id_1based: u32,
    record: &RawAuditChainRecord,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> Option<Vec<Residue>> {
    let hdr = record.header.as_str();
    let raw_seq = record.raw_seq.as_str();
    let mut residues = Vec::with_capacity(raw_seq.len());
    let mut stats = ParsedChainAnomalyStats::new();
    let mut pending_stops = 0usize;
    let mut pending_stop_pos1 = 1u16;
    for ch in raw_seq.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        if !ch.is_ascii() {
            stats.invalid_chars += 1;
            continue;
        }
        let b = ch as u8;
        if b == b'-' || b == b'.' {
            stats.gap_chars += 1;
            continue;
        }
        if b == b'*' {
            if pending_stops == 0 {
                pending_stop_pos1 = u16::try_from(residues.len() + 1).unwrap_or(u16::MAX);
            }
            pending_stops += 1;
            continue;
        }
        if record.syntax == AuditInputSyntax::Fasta && b == b':' {
            stats.fasta_colon_chars += 1;
            continue;
        }
        let upper = b.to_ascii_uppercase();
        if let Some(res) = Residue::from_ascii(b) {
            if pending_stops > 0 {
                stats.record_internal_stops(pending_stops, pending_stop_pos1);
                pending_stops = 0;
            }
            if res.as_u8() < 20 {
                stats.canonical_20_count += 1;
            }
            if matches!(upper, b'X' | b'B' | b'Z' | b'J' | b'O') {
                let pos1 = u16::try_from(residues.len() + 1).unwrap_or(u16::MAX);
                stats.record_ambiguous(upper, pos1);
            }
            residues.push(res);
        } else {
            stats.invalid_chars += 1;
        }
    }
    if residues.is_empty() {
        let empty_msg = match record.syntax {
            AuditInputSyntax::Fasta => format!(
                "FASTA record #{} ('{hdr}') contains zero canonical amino acid residues.",
                raw_record_idx + 1
            ),
            AuditInputSyntax::RawColonDelimited => format!(
                "Input segment #{} ('{hdr}') contains zero canonical amino acid residues.",
                raw_record_idx + 1
            ),
        };
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain_header(
                None,
                hdr,
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::InputValidation,
                None,
                AuditDiagnosticCode::EmptySequence,
                empty_msg,
            )
            .with_remediation("Provide at least one valid amino acid residue."),
        );
        return None;
    }
    append_parsed_chain_anomaly_diagnostics(chain_id_1based, hdr, &residues, &stats, diagnostics);
    Some(residues)
}

pub(super) fn finalize_empty_audit_report(
    intent: ConstructCompartmentIntent,
    diagnostics: Vec<ConstructDiagnosticItemDto>,
) -> ConstructAuditReportDto {
    let mut rep = ConstructAuditReportDto {
        vault: None,
        status: ConstructPreFlightStatus::Error,
        error_count: 0,
        warning_count: 0,
        info_count: 0,
        skipped_count: 0,
        pass_count: 0,
        intent,
        novelty_status: ConstructNoveltyStatus::None,
        paired_species_count: 0,
        operon_pair_count: 0,
        compartment_conflict: false,
        compartment_summary: String::new(),
        cofactors: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        diagnostics,
        post_crop_diagnostics: Vec::new(),
        chains: Vec::new(),
        batch_leaderboard: None,
        dms_window: None,
    };
    recompute_report_counts_and_sort(&mut rep);
    rep
}

#[inline]
const fn status_severity_rank(status: ConstructPreFlightStatus) -> u8 {
    match status {
        ConstructPreFlightStatus::Pass => 0,
        ConstructPreFlightStatus::Warning => 1,
        ConstructPreFlightStatus::Error => 2,
    }
}

#[inline]
const fn max_preflight_status(
    a: ConstructPreFlightStatus,
    b: ConstructPreFlightStatus,
) -> ConstructPreFlightStatus {
    if status_severity_rank(a) >= status_severity_rank(b) {
        a
    } else {
        b
    }
}

fn chain_own_raw_status(
    diagnostics: &[ConstructDiagnosticItemDto],
    chain_id: u32,
) -> ConstructPreFlightStatus {
    let mut c_err = 0usize;
    let mut c_warn = 0usize;
    for d in diagnostics {
        if d.chain_id == Some(chain_id) {
            match d.severity {
                ConstructDiagnosticSeverity::Error => c_err += 1,
                ConstructDiagnosticSeverity::Warning => c_warn += 1,
                _ => {}
            }
        }
    }
    ConstructPreFlightStatus::from_counts(c_err, c_warn)
}

fn chain_inherited_raw_status(
    diagnostics: &[ConstructDiagnosticItemDto],
    chain_id: u32,
    rep_id: u32,
) -> ConstructPreFlightStatus {
    // Non-InputValidation categories where this duplicate chain emitted its own audit diagnostics
    // supersede the representative's diagnostics in those same categories (INV-5).
    let mut superseded_mask = 0u16;
    for d in diagnostics {
        if d.chain_id == Some(chain_id)
            && d.category != ConstructDiagnosticCategory::InputValidation
        {
            superseded_mask |= 1u16 << (d.category as u8);
        }
    }
    let mut rep_err = 0usize;
    let mut rep_warn = 0usize;
    for d in diagnostics {
        if d.chain_id == Some(rep_id)
            && d.category != ConstructDiagnosticCategory::InputValidation
            && (superseded_mask & (1u16 << (d.category as u8))) == 0
        {
            match d.severity {
                ConstructDiagnosticSeverity::Error => rep_err += 1,
                ConstructDiagnosticSeverity::Warning => rep_warn += 1,
                _ => {}
            }
        }
    }
    ConstructPreFlightStatus::from_counts(rep_err, rep_warn)
}

fn sort_diagnostic_slice(diags: &mut [ConstructDiagnosticItemDto]) {
    diags.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.chain_id.cmp(&b.chain_id))
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.span.cmp(&b.span))
    });
}

pub(super) fn recompute_report_counts_and_sort(report: &mut ConstructAuditReportDto) {
    sort_diagnostic_slice(&mut report.diagnostics);
    sort_diagnostic_slice(&mut report.post_crop_diagnostics);
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    let mut skipped_count = 0usize;
    let mut pass_count = 0usize;
    for d in &report.diagnostics {
        match d.severity {
            ConstructDiagnosticSeverity::Error => error_count += 1,
            ConstructDiagnosticSeverity::Warning => warning_count += 1,
            ConstructDiagnosticSeverity::Info => info_count += 1,
            ConstructDiagnosticSeverity::Skipped => skipped_count += 1,
            ConstructDiagnosticSeverity::Pass => pass_count += 1,
        }
    }
    report.error_count = error_count;
    report.warning_count = warning_count;
    report.info_count = info_count;
    report.skipped_count = skipped_count;
    report.pass_count = pass_count;
    for chain in &mut report.chains {
        let own_status = chain_own_raw_status(&report.diagnostics, chain.chain_id);
        chain.status = match chain.identical_to_chain_id {
            Some(rep_id) => {
                let inherited =
                    chain_inherited_raw_status(&report.diagnostics, chain.chain_id, rep_id);
                max_preflight_status(inherited, own_status)
            }
            None => own_status,
        };
    }
    report.status = ConstructPreFlightStatus::from_counts(report.error_count, report.warning_count);
}
