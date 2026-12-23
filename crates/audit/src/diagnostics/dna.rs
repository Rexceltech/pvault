//! Stage-4 DNA Synthesis, Start-Codon & Skip Diagnostic Emission (`pvault_audit::diagnostics::dna`,
//! `INV-AUDIT-WRITEONLY-SINK-1`, `INV-DNA-SYNTHESIS-ISSUE-SYNC`).

use super::codes::{AuditConflictCode, AuditSkippedCode};
use super::sink::DiagnosticSink;
use crate::dna::{ChainDnaReportDto, ConstructDnaReportDto};
use crate::dto::{AuditConflictDto, ChainViabilityDto};
use pvault_core::dna::{
    DnaEditReason, DnaOptimizationResultDto, DnaQcMetricsDto, RestrictionSiteSpec,
    collect_unresolved_qc_hazard_codon_spans, translate_triplet,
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
    if qc.rare_codon_stalls > 0 {
        parts.push(format!("{} host rare-codon stall(s)", qc.rare_codon_stalls));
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

fn collect_homomer_affected_ids(
    chain_id: u32,
    report_chains: &[ChainViabilityDto],
) -> Option<Vec<u32>> {
    let homomer_copies: Vec<u32> = report_chains
        .iter()
        .filter(|c| c.identical_to_chain_id == Some(chain_id))
        .map(|c| c.chain_id)
        .collect();
    if homomer_copies.is_empty() {
        return None;
    }
    let mut affected = Vec::with_capacity(homomer_copies.len() + 1);
    affected.push(chain_id);
    affected.extend(homomer_copies);
    Some(affected)
}

fn emit_dna_skipped(ch: &ChainDnaReportDto, reason: &str, sink: &mut DiagnosticSink) {
    sink.emit_skipped_chain(
        ch.chain_id,
        AuditSkippedCode::DnaOptimizationSkipped,
        format!(
            "Codon optimization skipped for chain '{}' (#{}): {reason}",
            ch.header, ch.chain_id
        ),
    );
}

/// Emits `DNA_MISSING_START_CODON` conflict when `optimized_dna` lacks a valid initiator codon;
/// returns `true` iff the conflict fired (`INV-W9-DNA-FINALIZER-10`).
fn emit_dna_missing_start_codon_conflict(
    chain_id: u32,
    header: &str,
    opt: &DnaOptimizationResultDto,
    report_chains: &[ChainViabilityDto],
    sink: &mut DiagnosticSink,
) -> bool {
    let Some(dna) = opt.optimized_dna.as_deref() else {
        return false;
    };
    let bytes = dna.as_bytes();
    if bytes.len() < 3 {
        return false;
    }
    let triplet = [bytes[0], bytes[1], bytes[2]];
    if opt.transl_table.is_start_triplet(triplet) {
        return false;
    }
    let codon_txt = &dna[..3];
    let aa_char = translate_triplet(opt.transl_table, triplet, false).map_or('?', Residue::to_char);
    let mut conflict = AuditConflictDto::for_chain_span(
        chain_id,
        ConstructSpan1::from_raw_1based(1, 1),
        AuditConflictCode::DnaMissingStartCodon,
        format!(
            "Codon-optimized DNA for chain '{header}' begins with '{codon_txt}' ({aa_char}) rather than a start codon (ATG); valid as a cloning insert for an N-terminal leader/fusion vector, but lacks a standalone initiation codon.",
        ),
    );
    if let Some(ids) = collect_homomer_affected_ids(chain_id, report_chains) {
        conflict = conflict.with_chain_ids(ids);
    }
    sink.emit_conflict(conflict);
    true
}

/// Emits `DNA_SYNTHESIS_HAZARD_UNRESOLVED` conflict with real bounded failing QC hazard codon
/// intervals from [`collect_unresolved_qc_hazard_codon_spans`] (`INV-W9-DNA-FINALIZER-10`);
/// returns `true` iff the conflict fired.
fn emit_dna_unresolved_hazard_conflict(
    chain_id: u32,
    header: &str,
    opt: &DnaOptimizationResultDto,
    report_chains: &[ChainViabilityDto],
    avoid_enzymes: &[RestrictionSiteSpec],
    sink: &mut DiagnosticSink,
) -> bool {
    if opt.after_qc.synthesis_ready && opt.after_qc.restriction_hits == 0 {
        return false;
    }
    let summary = summarize_unresolved_dna_hazards(&opt.after_qc);
    let protein_len = report_chains
        .iter()
        .find(|c| c.chain_id == chain_id)
        .map_or(0usize, |c| c.seq_len);
    let mut spans: Vec<ConstructSpan1> = opt.optimized_dna.as_deref().map_or_default(|dna| {
        collect_unresolved_qc_hazard_codon_spans(
            dna.as_bytes(),
            protein_len,
            opt.host,
            opt.transl_table,
            avoid_enzymes,
        )
    });
    if spans.is_empty() {
        spans = opt
            .edits
            .iter()
            .filter(|e| e.reason == DnaEditReason::UnresolvedHazard)
            .filter_map(|e| ConstructSpan1::from_raw_1based(e.codon_pos1, e.codon_pos1))
            .collect();
    }
    let mut conflict = AuditConflictDto::for_chain(
        chain_id,
        spans,
        AuditConflictCode::DnaSynthesisHazardUnresolved,
        format!(
            "Codon-optimized DNA for chain '{header}' ({}) has unresolved synthesis hazards: {summary}.",
            opt.host.display_label()
        ),
    );
    if let Some(ids) = collect_homomer_affected_ids(chain_id, report_chains) {
        conflict = conflict.with_chain_ids(ids);
    }
    sink.emit_conflict(conflict);
    true
}

/// Emits Stage-4 DNA diagnostics (`DnaOptimizationSkipped` in `skipped[]`, `DnaMissingStartCodon`
/// and `DnaSynthesisHazardUnresolved` in `conflicts[]`) AND reconciles
/// `opt.after_qc.synthesis_ready = false` whenever ANY `DNA_*` conflict fires for that chain
/// (`INV-W9-DNA-FINALIZER-10`, `INV-DNA-SYNTHESIS-ISSUE-SYNC`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_dna_synthesis_hazard_diagnostics(
    dna_report: &mut ConstructDnaReportDto,
    report_chains: &[ChainViabilityDto],
    avoid_enzymes: &[RestrictionSiteSpec],
    sink: &mut DiagnosticSink,
) {
    for ch in &mut dna_report.chains {
        let chain_id = ch.chain_id;
        let Some(ref mut opt) = ch.optimization else {
            let is_homomer_copy = report_chains
                .iter()
                .find(|c| c.chain_id == chain_id)
                .is_some_and(|c| c.identical_to_chain_id.is_some());
            if !is_homomer_copy && let Some(ref reason) = ch.skipped_reason {
                emit_dna_skipped(ch, reason, sink);
            }
            continue;
        };
        let header = ch.header.as_str();
        let missing_start =
            emit_dna_missing_start_codon_conflict(chain_id, header, opt, report_chains, sink);
        let unresolved_hazard = emit_dna_unresolved_hazard_conflict(
            chain_id,
            header,
            opt,
            report_chains,
            avoid_enzymes,
            sink,
        );
        if missing_start {
            opt.after_qc.synthesis_ready = false;
            opt.after_qc
                .push_blocker(AuditConflictCode::DnaMissingStartCodon.as_str());
        }
        if unresolved_hazard {
            opt.after_qc.synthesis_ready = false;
            opt.after_qc
                .push_blocker(AuditConflictCode::DnaSynthesisHazardUnresolved.as_str());
        }
    }
}

/// Post-partition DNA readiness reconciler (`INV-W12-DNA-READINESS-HONESTY-8`,
/// `INV-AUDIT-WRITEONLY-SINK-1`, `INV-W9-DNA-FINALIZER-10`).
///
/// Inspects strictly the immutable finalized `conflicts` slice (never reading back a live
/// `DiagnosticSink`): whenever any chain has `>= 1` active non-DNA biological conflict (matched
/// transitively across `chain_id`, `chain_ids`, `identical_to_chain_id`, or complex-scoped
/// biological conflicts), forces `opt.after_qc.synthesis_ready = false` while keeping the emitted
/// optimized DNA/primers intact and emits a concise `DNA_BIOLOGICAL_CONFLICT_CAVEAT` observation.
pub(crate) fn reconcile_dna_readiness_against_biological_conflicts(
    dna_report: &mut ConstructDnaReportDto,
    report_chains: &[ChainViabilityDto],
    conflicts: &[crate::dto::AuditConflictDto],
    sink: &mut DiagnosticSink,
) {
    if conflicts.is_empty() {
        return;
    }
    for ch in &mut dna_report.chains {
        let Some(ref mut opt) = ch.optimization else {
            continue;
        };
        let chain_id = ch.chain_id;
        let chain_meta = report_chains.iter().find(|c| c.chain_id == chain_id);
        let is_homomer_copy = chain_meta.is_some_and(|c| c.identical_to_chain_id.is_some());
        let rep_id = chain_meta
            .and_then(|c| c.identical_to_chain_id)
            .unwrap_or(chain_id);

        let mut bio_codes: Vec<&'static str> = Vec::new();
        for c in conflicts {
            if matches!(
                c.code,
                AuditConflictCode::DnaMissingStartCodon
                    | AuditConflictCode::DnaSynthesisHazardUnresolved
            ) {
                continue;
            }
            let applies = c.affects_chain(chain_id)
                || c.affects_chain(rep_id)
                || (c.chain_id.is_none() && c.chain_ids.is_empty());
            if applies {
                let code_str = c.code.as_str();
                if !bio_codes.contains(&code_str) {
                    bio_codes.push(code_str);
                }
            }
        }
        if bio_codes.is_empty() {
            continue;
        }
        let oligo_qc_ready = opt.after_qc.synthesis_ready;
        opt.after_qc.synthesis_ready = false;
        for &code in &bio_codes {
            opt.after_qc.push_blocker(code);
        }
        if !is_homomer_copy {
            let qc_note = if oligo_qc_ready {
                "Oligo synthesis QC passed, but `synthesis_ready` is forced false due to active biological construct conflict(s)"
            } else {
                "DNA `synthesis_ready` is blocked by both oligo QC and active biological construct conflict(s)"
            };
            let mut obs = crate::dto::AuditObservationDto::for_chain(
                chain_id,
                Vec::new(),
                crate::diagnostics::AuditObservationCode::DnaBiologicalConflictCaveat,
                format!(
                    "{qc_note} on chain '{}': {}. Optimized DNA is still emitted for inspection; resolve biological conflicts before ordering.",
                    ch.header,
                    bio_codes.join(", ")
                ),
            );
            if let Some(ids) = collect_homomer_affected_ids(chain_id, report_chains) {
                obs = obs.with_chain_ids(ids);
            }
            sink.emit_observation(obs);
        }
    }
}

#[cfg(test)]
mod dna_blocker_tests {
    use super::*;
    use crate::ChainDnaReportDto;
    use crate::dto::{AuditConflictDto, ChainViabilityDto, EvidenceCoverageDto};
    use pvault_core::dna::{
        DnaCodonHost, DnaInputMode, DnaOptimizationResultDto, DnaQcMetricsDto, DnaTranslTable,
    };

    #[test]
    fn reconcile_dna_readiness_records_deduped_conflict_blockers() {
        let mut dna_report = ConstructDnaReportDto {
            input_mode: DnaInputMode::Off,
            dna_resource_uri: None,
            chains: vec![ChainDnaReportDto {
                chain_id: 1,
                header: "C1".to_owned(),
                translation: None,
                optimization: Some(DnaOptimizationResultDto {
                    host: DnaCodonHost::EColiK12,
                    transl_table: DnaTranslTable::Bacterial11,
                    optimized_dna: Some("ATGAAATAA".to_owned()),
                    length_bp: 9,
                    includes_stop_codon: true,
                    dna_spilled: false,
                    before_qc: None,
                    after_qc: DnaQcMetricsDto {
                        cai: 0.9,
                        gc_pct: 45.0,
                        min_window_gc_pct: 45.0,
                        max_window_gc_pct: 45.0,
                        rare_codon_stalls: 0,
                        restriction_hits: 0,
                        cryptic_motif_hits: 0,
                        homopolymer_runs: 0,
                        direct_repeat_hits: 0,
                        five_prime_hairpin_stem_bp: 0,
                        synthesis_ready: true,
                        synthesis_ready_blockers: Vec::new(),
                        screened_enzymes: Vec::new(),
                    },
                    edits_total_count: 0,
                    edits_summary: None,
                    edits: Vec::new(),
                    forward_primer: None,
                    reverse_primer: None,
                }),
                skipped_reason: None,
            }],
        };
        let chains = vec![ChainViabilityDto::new_stub(
            1,
            None,
            "C1".to_owned(),
            2,
            EvidenceCoverageDto::default(),
        )];
        let conflicts = vec![
            AuditConflictDto::for_chain(
                1,
                Vec::new(),
                AuditConflictCode::TmInCytosolic,
                "TM in cytosolic".to_owned(),
            ),
            AuditConflictDto::for_chain(
                1,
                Vec::new(),
                AuditConflictCode::TmInCytosolic,
                "duplicate TM conflict".to_owned(),
            ),
        ];
        let mut sink = DiagnosticSink::new();
        reconcile_dna_readiness_against_biological_conflicts(
            &mut dna_report,
            &chains,
            &conflicts,
            &mut sink,
        );
        let qc = &dna_report.chains[0]
            .optimization
            .as_ref()
            .expect("opt")
            .after_qc;
        assert!(!qc.synthesis_ready);
        assert_eq!(qc.synthesis_ready_blockers, vec!["TM_IN_CYTOSOLIC"]);
    }
}
