//! Tolerant Multi-Chain FASTA & Raw-Sequence Parser (`pvault_query::service::audit::fasta_input`).

use super::dto::{ConstructAuditReportDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus};
use crate::colabfold::ParsedFastaChain;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus,
};
use pvault_core::types::Residue;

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

struct RawAuditChainRecord {
    header: String,
    raw_header: String,
    raw_seq: String,
}

/// Tolerantly parses one or more FASTA records (or `:`-separated raw amino-acid chains) up to
/// [`MAX_AUDIT_CHAINS`] and [`MAX_AUDIT_RESIDUES`], stripping non-IUPAC formatting
/// characters while recording structured validation diagnostics.
#[must_use]
pub fn parse_audit_chains_tolerant(raw_q: &str) -> TolerantParsedChains {
    let trimmed = raw_q.trim();
    if trimmed.is_empty() {
        return TolerantParsedChains {
            chains: Vec::new(),
            diagnostics: vec![ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Error,
                category: ConstructDiagnosticCategory::InputValidation,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "EMPTY_SEQUENCE".to_owned(),
                message: "No amino acid sequence provided for construct audit.".to_owned(),
                remediation: Some(
                    "Paste one or more protein sequences in FASTA or raw amino acid format."
                        .to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            }],
        };
    }

    let raw_records = extract_raw_audit_records(trimmed);
    let raw_chain_count = raw_records.len();
    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut diagnostics = Vec::new();
    let mut total_residues = 0usize;
    let mut residue_budget_truncated = false;

    for (idx, record) in raw_records.into_iter().take(MAX_AUDIT_CHAINS).enumerate() {
        let Some(mut residues) =
            parse_single_audit_chain_record(idx, &record.header, &record.raw_seq, &mut diagnostics)
        else {
            continue;
        };
        let rem = MAX_AUDIT_RESIDUES.saturating_sub(total_residues);
        if rem == 0 {
            residue_budget_truncated = true;
            break;
        }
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
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: None,
            chain_header: None,
            span_1based: None,
            code: "AUDIT_INPUT_TRUNCATED_WARN".to_owned(),
            message: format!(
                "Audit input exceeded ceiling ({raw_chain_count} chain(s) submitted; capped at {MAX_AUDIT_CHAINS} chains and {MAX_AUDIT_RESIDUES} total aa)."
            ),
            remediation: Some(
                "Split giant hetero-oligomeric assemblies into sub-complexes of <= 16 chains and <= 16,384 aa."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    for (j, cj) in chains.iter().enumerate() {
        if let Some((i, ci)) = chains[..j]
            .iter()
            .enumerate()
            .find(|(_, prev)| prev.residues == cj.residues)
        {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Info,
                category: ConstructDiagnosticCategory::InputValidation,
                chain_index: Some(j),
                chain_header: Some(cj.header.clone()),
                span_1based: None,
                code: "DUPLICATE_CHAIN_SEQUENCE".to_owned(),
                message: format!(
                    "Chain #{} ('{}') is sequence-identical to Chain #{} ('{}'); auditing as homo-oligomeric subunit stoichiometry.",
                    j + 1,
                    cj.header,
                    i + 1,
                    ci.header
                ),
                remediation: None,
                action_kind: None,
                action_payload: None,
            });
        }
    }
}

fn extract_raw_audit_records(trimmed: &str) -> Vec<RawAuditChainRecord> {
    let normalized: std::borrow::Cow<'_, str> =
        if trimmed.contains("\\n") || trimmed.contains("\\r") {
            std::borrow::Cow::Owned(trimmed.replace("\\r\\n", "\n").replace("\\n", "\n"))
        } else {
            std::borrow::Cow::Borrowed(trimmed)
        };

    let mut raw_records: Vec<RawAuditChainRecord> = Vec::new();
    if normalized.trim_start().starts_with('>') {
        let mut cur_hdr: Option<(String, String)> = None;
        let mut cur_seq = String::new();
        for line in normalized.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some((prev_short, prev_raw)) = cur_hdr.take() {
                    raw_records.push(RawAuditChainRecord {
                        header: prev_short,
                        raw_header: prev_raw,
                        raw_seq: std::mem::take(&mut cur_seq),
                    });
                }
                let raw_trimmed = hdr.trim();
                let clean = raw_trimmed
                    .split_whitespace()
                    .next()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("101")
                    .to_owned();
                let full_raw = if raw_trimmed.is_empty() {
                    clean.clone()
                } else {
                    raw_trimmed.to_owned()
                };
                cur_hdr = Some((clean, full_raw));
            } else {
                cur_seq.push_str(line);
            }
        }
        if let Some((last_short, last_raw)) = cur_hdr.take() {
            raw_records.push(RawAuditChainRecord {
                header: last_short,
                raw_header: last_raw,
                raw_seq: cur_seq,
            });
        }
    } else {
        for (idx, part) in normalized.split(':').enumerate() {
            let id = format!("{}", 101 + idx);
            raw_records.push(RawAuditChainRecord {
                header: id.clone(),
                raw_header: id,
                raw_seq: part.to_owned(),
            });
        }
    }
    raw_records
}

fn parse_single_audit_chain_record(
    idx: usize,
    hdr: &str,
    raw_seq: &str,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> Option<Vec<Residue>> {
    let mut residues = Vec::with_capacity(raw_seq.len());
    let mut invalid_chars = 0usize;
    let mut acgtu_count = 0usize;
    for b in raw_seq.bytes() {
        if b.is_ascii_whitespace() || b == b'-' || b == b'.' || b == b'*' {
            continue;
        }
        if matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T' | b'U') {
            acgtu_count += 1;
        }
        if let Some(res) = Residue::from_ascii(b) {
            residues.push(res);
        } else {
            invalid_chars += 1;
        }
    }
    if invalid_chars > 0 {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: Some(idx),
            chain_header: Some(hdr.to_owned()),
            span_1based: None,
            code: "NON_IUPAC_CHARACTERS_STRIPPED".to_owned(),
            message: format!(
                "Ignored {invalid_chars} non-canonical character(s) in chain '{hdr}'."
            ),
            remediation: Some(
                "Remove digits, ambiguous symbols ('X', 'B', 'Z'), or formatting artifacts."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
    if residues.is_empty() {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Error,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: Some(idx),
            chain_header: Some(hdr.to_owned()),
            span_1based: None,
            code: "EMPTY_SEQUENCE".to_owned(),
            message: format!(
                "Chain {} contains zero canonical amino acid residues.",
                idx + 1
            ),
            remediation: Some("Provide at least one valid amino acid residue.".to_owned()),
            action_kind: None,
            action_payload: None,
        });
        return None;
    }
    if residues.len() >= 20 && acgtu_count * 100 >= residues.len() * 85 {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Error,
            category: ConstructDiagnosticCategory::InputValidation,
            chain_index: Some(idx),
            chain_header: Some(hdr.to_owned()),
            span_1based: Some([1, u16::try_from(residues.len()).unwrap_or(u16::MAX)]),
            code: "NUCLEOTIDE_LIKE_SEQUENCE".to_owned(),
            message: format!(
                "Chain '{hdr}' is >= 85% A/C/G/T ({acgtu_count}/{} residues) and appears to be an untranslated DNA/RNA sequence.",
                residues.len()
            ),
            remediation: Some(
                "Translate the nucleotide coding sequence (CDS) into protein amino acids before auditing."
                    .to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
    }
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
        cofactor_summary: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        diagnostics,
        chains: Vec::new(),
        epistasis_gating_mode: None,
        epistasis: None,
        batch_leaderboard: None,
        dms_window: None,
    };
    recompute_report_counts_and_sort(&mut rep);
    rep
}

pub(super) fn recompute_report_counts_and_sort(report: &mut ConstructAuditReportDto) {
    report.diagnostics.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.chain_index.cmp(&b.chain_index))
            .then_with(|| (a.category as u8).cmp(&(b.category as u8)))
    });
    report.error_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    report.warning_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    report.info_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Info)
        .count();
    report.skipped_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
        .count();
    report.pass_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Pass)
        .count();
    for chain in &mut report.chains {
        let c_err = report
            .diagnostics
            .iter()
            .filter(|d| {
                d.chain_index == Some(chain.chain_index)
                    && d.severity == ConstructDiagnosticSeverity::Error
            })
            .count();
        let c_warn = report
            .diagnostics
            .iter()
            .filter(|d| {
                d.chain_index == Some(chain.chain_index)
                    && d.severity == ConstructDiagnosticSeverity::Warning
            })
            .count();
        chain.status = ConstructPreFlightStatus::from_counts(c_err, c_warn);
    }
    report.status = ConstructPreFlightStatus::from_counts(report.error_count, report.warning_count);
}
