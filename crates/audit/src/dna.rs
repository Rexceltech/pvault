//! Construct Audit DNA Translation & Codon-Optimization Orchestration (`pvault_audit::dna`).
//!
//! Wires `pvault_core::dna` into `ConstructAuditReportDto` with `0 ns` / `0 B` overhead when
//! `dna_input_mode == DnaInputMode::Off && !emit_dna` (`INV-DNA-CODON-OPT-1`).

use crate::chain_eval::ChainAuditExecutionMode;
use crate::chain_eval::frames::PreparedChain;
use crate::diagnostics::AuditIssueCode;
use crate::dto::{
    AuditDetailLevel, AuditIssueDto, AuditIssueSeverity, ChainViabilityDto, ConstructAuditQuery,
    ConstructAuditReportDto,
};
use crate::fasta_input::{ChainDnaTranslationRecord, recompute_normalized_report_counts_and_sort};
use pvault_core::biophysics::ConstructDiagnosticCategory;
use pvault_core::dna::{
    DnaCodonHost, DnaEditReason, DnaInputMode, DnaOptimizationResultDto, DnaOptimizeConfig,
    DnaOptimizeInput, DnaQcMetricsDto, DnaTranslationMetadataDto, optimize_coding_dna,
    resolve_avoid_enzymes,
};
use pvault_core::types::ConstructSpan1;
use serde::{Deserialize, Serialize};

/// Per-chain DNA ORF translation provenance and/or synthesis-ready codon-optimization report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChainDnaReportDto {
    pub chain_id: u32,
    pub header: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translation: Option<DnaTranslationMetadataDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization: Option<DnaOptimizationResultDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Construct-level DNA I/O and codon-optimization section on [`crate::ConstructAuditReportDto`].
///
/// Completely omitted (`None`, `0 B`) on default protein audits (`dna_input_mode == Off && !emit_dna`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructDnaReportDto {
    pub input_mode: DnaInputMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chains: Vec<ChainDnaReportDto>,
    /// Optional MCP drill-down URI (`pvault://audit/@a_xxxx/dna`) set when raw DNA/edits are spilled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dna_resource_uri: Option<String>,
}

/// Builds the optional [`ConstructDnaReportDto`] for a finalized construct audit.
///
/// Returns `Ok(None)` with zero allocations when `translations` is empty and `query.emit_dna` is
/// `false`.
pub(crate) fn build_construct_dna_report(
    query: &ConstructAuditQuery<'_>,
    prepared: &[PreparedChain],
    report_chains: &[ChainViabilityDto],
    translations: &[ChainDnaTranslationRecord],
) -> anyhow::Result<Option<ConstructDnaReportDto>> {
    let emit_dna = query.emit_dna.is_enabled();
    if !emit_dna && translations.is_empty() {
        return Ok(None);
    }

    let avoid_enzymes = if emit_dna {
        resolve_avoid_enzymes(query.avoid_enzymes).map_err(|e| anyhow::anyhow!("{e}"))?
    } else {
        Vec::new()
    };
    let host = DnaCodonHost::from_effective_host(query.policy().effective_host);

    let mut out_chains = Vec::with_capacity(report_chains.len());
    for (idx, chain_dto) in report_chains.iter().enumerate() {
        let translation = translations
            .iter()
            .find(|t| t.chain_id == chain_dto.chain_id)
            .map(|t| t.metadata.clone());

        if !emit_dna && translation.is_none() {
            continue;
        }

        let (optimization, skipped_reason) = if !emit_dna {
            (None, None)
        } else if let Some(rep_id) = chain_dto.identical_to_chain_id {
            (
                None,
                Some(format!(
                    "Sequence-identical homomer copy of Chain #{rep_id}; reuse Chain #{rep_id} DNA."
                )),
            )
        } else if let Some(prep) = prepared.get(idx) {
            if matches!(
                prep.execution_mode,
                ChainAuditExecutionMode::FullProtein | ChainAuditExecutionMode::ShortPeptide1dOnly
            ) {
                let orig_cds = translation
                    .as_ref()
                    .and_then(|t| t.original_cds_dna.as_deref());
                match optimize_coding_dna(&DnaOptimizeInput {
                    protein_residues: &prep.expressed_chain.residues,
                    original_cds_dna: orig_cds,
                    wt_protein_residues: None,
                    config: DnaOptimizeConfig {
                        host,
                        avoid_enzymes: avoid_enzymes.clone(),
                        include_stop_codon: true,
                        ..DnaOptimizeConfig::default()
                    },
                }) {
                    Ok(opt) => (Some(opt), None),
                    Err(msg) => (None, Some(msg)),
                }
            } else {
                (
                    None,
                    Some(
                        "Chain failed pre-flight sequence validation; DNA synthesis skipped."
                            .to_owned(),
                    ),
                )
            }
        } else {
            (None, None)
        };

        out_chains.push(ChainDnaReportDto {
            chain_id: chain_dto.chain_id,
            header: chain_dto.header.clone(),
            translation,
            optimization,
            skipped_reason,
        });
    }

    if out_chains.is_empty() {
        return Ok(None);
    }

    Ok(Some(ConstructDnaReportDto {
        input_mode: query.dna_input_mode,
        chains: out_chains,
        dna_resource_uri: None,
    }))
}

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

/// Surfaces unresolved DNA synthesis / restriction-site hazards (`!after_qc.twist_idt_ready` or
/// `after_qc.restriction_hits > 0`) as `Warning` [`AuditDiagnosticCode::DnaSynthesisHazardUnresolved`]
/// issues covering both each representative chain and any sequence-identical homomer copies reusing
/// its DNA (`INV-DNA-SYNTHESIS-ISSUE-SYNC`).
#[must_use]
pub(crate) fn collect_dna_synthesis_hazard_issues(
    dna_report: &ConstructDnaReportDto,
    report_chains: &[ChainViabilityDto],
) -> Vec<AuditIssueDto> {
    let mut issues = Vec::new();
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
        issues.push(issue);
    }
    issues
}

/// Compacts a [`ConstructDnaReportDto`] in-place for [`AuditDetailLevel::Summary`] responses
/// (`RW-14`, `INV-W1B-6`), clearing bulky raw coding DNA strings (`original_cds_dna`,
/// `optimized_dna`) and verbose per-codon `edits[]` while setting `dna_spilled = true` and
/// preserving QC metrics, `length_bp`, `edits_total_count`, `host`, `transl_table`, and primers.
pub(crate) fn compact_dna_report_for_summary(dna: &mut ConstructDnaReportDto) {
    for ch in &mut dna.chains {
        if let Some(ref mut tr) = ch.translation {
            tr.original_cds_dna = None;
        }
        if let Some(ref mut opt) = ch.optimization {
            opt.optimized_dna = None;
            opt.edits.clear();
            opt.dna_spilled = true;
        }
    }
}

/// Attaches the optional [`ConstructDnaReportDto`] onto `report`, surfaces any unresolved DNA
/// synthesis hazards (`DnaSynthesisHazardUnresolved`) into `report.issues` with atomic
/// count/status recomputation (`INV-DNA-SYNTHESIS-ISSUE-SYNC`), and compacts bulky raw DNA/edit
/// payloads under [`AuditDetailLevel::Summary`] (`INV-W1B-6`) strictly *after* hazard-span
/// extraction.
pub(crate) fn attach_construct_dna_report_and_hazards(
    report: &mut ConstructAuditReportDto,
    query: &ConstructAuditQuery<'_>,
    prepared: &[PreparedChain],
    translations: &[ChainDnaTranslationRecord],
) -> anyhow::Result<()> {
    report.dna = build_construct_dna_report(query, prepared, &report.chains, translations)?;
    if let Some(ref dna_report) = report.dna {
        let dna_issues = collect_dna_synthesis_hazard_issues(dna_report, &report.chains);
        if !dna_issues.is_empty() {
            report.issues.extend(dna_issues);
            recompute_normalized_report_counts_and_sort(report);
        }
    }
    if query.detail == AuditDetailLevel::Summary
        && let Some(ref mut dna_report) = report.dna
    {
        compact_dna_report_for_summary(dna_report);
    }
    Ok(())
}
