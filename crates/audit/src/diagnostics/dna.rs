//! Stage-4 DNA Synthesis, Start-Codon & Skip Diagnostic Emission (`pvault_audit::diagnostics::dna`,
//! `INV-AUDIT-WRITEONLY-SINK-1`, `INV-DNA-SYNTHESIS-ISSUE-SYNC`).

use super::codes::AuditIssueCode;
use super::sink::DiagnosticSink;
use crate::dna::{ChainDnaReportDto, ConstructDnaReportDto};
use crate::dto::{AuditIssueDto, AuditIssueSeverity, ChainViabilityDto};
use pvault_core::dna::{
    DnaEditReason, DnaOptimizationResultDto, DnaQcMetricsDto, translate_triplet,
};
use pvault_core::types::{ConstructSpan1, Residue};

fn summarize_unresolved_dna_hazards(qc: &DnaQcMetricsDto) -> String {
    let mut parts: Vec<String> = Vec::new();
    if qc.restriction_hits > 0 {
        parts.push(format!(
            "{} forbidden restriction site(s)",
            qc.restriction_hits
        ));
    }
    if qc.cryptic_motif_hits > 0 {
        parts.push(format!(
            "{} cryptic regulatory motif(s)",
            qc.cryptic_motif_hits
        ));
    }
    if qc.homopolymer_runs > 0 {
        parts.push(format!("{} >=6 bp homopolymer run(s)", qc.homopolymer_runs));
    }
    if qc.direct_repeat_hits > 0 {
        parts.push(format!(
            "{} >=10 bp direct repeat(s)",
            qc.direct_repeat_hits
        ));
    }
    if !(25.0..=65.0).contains(&qc.gc_pct)
        || qc.min_window_gc_pct < 25.0
        || qc.max_window_gc_pct > 65.0
    {
        parts.push(format!(
            "GC outside standard gene-synthesis 25-65% bounds (overall {:.1}%, 50-bp window {:.1}%-{:.1}%)",
            qc.gc_pct, qc.min_window_gc_pct, qc.max_window_gc_pct
        ));
    }
    if parts.is_empty() {
        "synthesis QC failed".to_owned()
    } else {
        parts.join("; ")
    }
}

fn attach_homomer_copies(
    issue: AuditIssueDto,
    chain_id: u32,
    report_chains: &[ChainViabilityDto],
) -> AuditIssueDto {
    let homomer_copies: Vec<u32> = report_chains
        .iter()
        .filter(|c| c.identical_to_chain_id == Some(chain_id))
        .map(|c| c.chain_id)
        .collect();
    if homomer_copies.is_empty() {
        return issue;
    }
    let mut affected = Vec::with_capacity(homomer_copies.len() + 1);
    affected.push(chain_id);
    affected.extend(homomer_copies);
    issue.with_chain_ids(affected)
}

fn emit_dna_skipped_warning(
    ch: &ChainDnaReportDto,
    reason: &str,
    report_chains: &[ChainViabilityDto],
    sink: &mut DiagnosticSink,
) {
    let issue = AuditIssueDto::for_chain(
        ch.chain_id,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::DnaOptimizationSkipped,
        format!(
            "Codon optimization skipped for chain '{}' (#{}): {reason}",
            ch.header, ch.chain_id
        ),
    )
    .with_remediation(
        "Resolve or substitute non-canonical residues (e.g., U/O/X) before standard codon optimization, or handle specialized recoding (such as SECIS-mediated UGA selenocysteine incorporation) outside standard gene synthesis.",
    );
    sink.emit_issue(attach_homomer_copies(issue, ch.chain_id, report_chains));
}

fn emit_dna_missing_start_codon_warning(
    ch: &ChainDnaReportDto,
    opt: &DnaOptimizationResultDto,
    report_chains: &[ChainViabilityDto],
    sink: &mut DiagnosticSink,
) {
    let Some(dna) = opt.optimized_dna.as_deref() else {
        return;
    };
    let bytes = dna.as_bytes();
    if bytes.len() < 3 {
        return;
    }
    let triplet = [bytes[0], bytes[1], bytes[2]];
    if opt.transl_table.is_start_triplet(triplet) {
        return;
    }
    let codon_txt = &dna[..3];
    let aa_char = translate_triplet(opt.transl_table, triplet, false).map_or('?', Residue::to_char);
    let issue = AuditIssueDto::for_chain(
        ch.chain_id,
        AuditIssueSeverity::Warning,
        ConstructSpan1::from_raw_1based(1, 1),
        AuditIssueCode::DnaMissingStartCodon,
        format!(
            "Codon-optimized DNA for chain '{}' begins with '{}' ({aa_char}) rather than a start codon (ATG); valid as a cloning insert for an N-terminal leader/fusion vector, but requires prepending ATG for standalone expression.",
            ch.header, codon_txt
        ),
    )
    .with_remediation(
        "Prepend an initiator Methionine (M / ATG) for standalone ORF expression, or clone in-frame downstream of a vector-encoded N-terminal leader or fusion tag.",
    );
    sink.emit_issue(attach_homomer_copies(issue, ch.chain_id, report_chains));
}

fn emit_dna_unresolved_hazard_warning(
    ch: &ChainDnaReportDto,
    opt: &DnaOptimizationResultDto,
    report_chains: &[ChainViabilityDto],
    sink: &mut DiagnosticSink,
) {
    if opt.after_qc.synthesis_ready && opt.after_qc.restriction_hits == 0 {
        return;
    }
    let summary = summarize_unresolved_dna_hazards(&opt.after_qc);
    let span = opt
        .edits
        .iter()
        .filter(|e| e.reason == DnaEditReason::UnresolvedHazard)
        .fold(None::<(u16, u16)>, |acc, e| {
            Some(match acc {
                Some((lo, hi)) => (lo.min(e.codon_pos1), hi.max(e.codon_pos1)),
                None => (e.codon_pos1, e.codon_pos1),
            })
        })
        .and_then(|(lo, hi)| ConstructSpan1::from_raw_1based(lo, hi));
    let issue = AuditIssueDto::for_chain(
        ch.chain_id,
        AuditIssueSeverity::Warning,
        span,
        AuditIssueCode::DnaSynthesisHazardUnresolved,
        format!(
            "Codon-optimized DNA for chain '{}' ({}) has unresolved synthesis hazards: {summary}.",
            ch.header,
            opt.host.display_label()
        ),
    )
    .with_remediation(
        "Inspect dna.chains[].optimization.edits (reason='unresolved_hazard'), relax the restriction enzyme list, or break unavoidable repeats/GC extremes via conservative coding-region edits before ordering gene synthesis.",
    );
    sink.emit_issue(attach_homomer_copies(issue, ch.chain_id, report_chains));
}

/// Emits Stage-4 DNA `Warning` diagnostics (`DnaOptimizationSkipped`, `DnaMissingStartCodon`,
/// `DnaSynthesisHazardUnresolved`) into `sink` strictly BEFORE `compact_dna_report_for_summary`
/// clears `optimized_dna`/`edits` and BEFORE Stage-5 report normalization
/// (`INV-DNA-SYNTHESIS-ISSUE-SYNC`, `INV-W1B-6`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_dna_synthesis_hazard_diagnostics(
    dna_report: &ConstructDnaReportDto,
    report_chains: &[ChainViabilityDto],
    sink: &mut DiagnosticSink,
) {
    for ch in &dna_report.chains {
        let Some(ref opt) = ch.optimization else {
            let is_homomer_copy = report_chains
                .iter()
                .find(|c| c.chain_id == ch.chain_id)
                .is_some_and(|c| c.identical_to_chain_id.is_some());
            if !is_homomer_copy && let Some(ref reason) = ch.skipped_reason {
                emit_dna_skipped_warning(ch, reason, report_chains, sink);
            }
            continue;
        };
        emit_dna_missing_start_codon_warning(ch, opt, report_chains, sink);
        emit_dna_unresolved_hazard_warning(ch, opt, report_chains, sink);
    }
}
