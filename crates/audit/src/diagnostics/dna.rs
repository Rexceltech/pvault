//! Stage-4 DNA Synthesis Hazard Diagnostic Emission (`pvault_audit::diagnostics::dna`,
//! `INV-AUDIT-WRITEONLY-SINK-1`, `INV-DNA-SYNTHESIS-ISSUE-SYNC`).

use super::codes::AuditIssueCode;
use super::sink::DiagnosticSink;
use crate::dna::ConstructDnaReportDto;
use crate::dto::{AuditIssueDto, AuditIssueSeverity, ChainViabilityDto};
use pvault_core::biophysics::ConstructDiagnosticCategory;
use pvault_core::dna::{DnaEditReason, DnaQcMetricsDto};
use pvault_core::types::ConstructSpan1;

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
            "GC outside Twist/IDT 25-65% bounds (overall {:.1}%, 50-bp window {:.1}%-{:.1}%)",
            qc.gc_pct, qc.min_window_gc_pct, qc.max_window_gc_pct
        ));
    }
    if parts.is_empty() {
        "synthesis QC failed".to_owned()
    } else {
        parts.join("; ")
    }
}

/// Emits `DnaSynthesisHazardUnresolved` (`Warning`) diagnostics into `sink` strictly BEFORE
/// `compact_dna_report_for_summary` clears `edits` and BEFORE Stage-5 report normalization
/// (`INV-DNA-SYNTHESIS-ISSUE-SYNC`, `INV-W1B-6`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_dna_synthesis_hazard_diagnostics(
    dna_report: &ConstructDnaReportDto,
    report_chains: &[ChainViabilityDto],
    sink: &mut DiagnosticSink,
) {
    for ch in &dna_report.chains {
        let Some(ref opt) = ch.optimization else {
            continue;
        };
        if opt.after_qc.twist_idt_ready && opt.after_qc.restriction_hits == 0 {
            continue;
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
        let mut issue = AuditIssueDto::for_chain(
            ch.chain_id,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::InputValidation,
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
        let homomer_copies: Vec<u32> = report_chains
            .iter()
            .filter(|c| c.identical_to_chain_id == Some(ch.chain_id))
            .map(|c| c.chain_id)
            .collect();
        if !homomer_copies.is_empty() {
            let mut affected = Vec::with_capacity(homomer_copies.len() + 1);
            affected.push(ch.chain_id);
            affected.extend(homomer_copies);
            issue = issue.with_chain_ids(affected);
        }
        sink.emit_issue(issue);
    }
}
