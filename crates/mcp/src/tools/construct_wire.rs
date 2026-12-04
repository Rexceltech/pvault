//! Lossless 2-Mode Compact MCP Construct Audit Wire & Executive Summary (`pvault_mcp::tools::construct_wire`).
//!
//! Architecture & Invariants (`INV-AUDIT-WIRE-NORM-1`, `INV-MCP-AUDIT-8K-COMPACT-3`,
//! `INV-MCP-STATELESS-CAPABILITY-HANDLE-4`):
//! - Serializes `canonical_raw` strictly from the **untrimmed** canonical `ConstructAuditReportDto`
//!   so REST/Web/CLI, spilled `report_path`/`download_url`, and `@a_*` drill-downs remain 100% lossless.
//! - Trims unrequested `epistasis`, repetitive `checks.chain_passed`, and bulky batch/DMS parent
//!   sub-objects on a separate MCP inline-projection buffer before enforcing the `<= 8,192 B`
//!   (`MAX_MCP_CONSTRUCT_AUDIT_BYTES`) inline cutoff.
//! - When `> 8,192 B` or `detail == "summary"`, spills the full untouched JSON losslessly to disk
//!   (`report_path` on `stdio`) or the remote artifact store (`download_url` on HTTP MCP), registers
//!   a session/capability `@a_*` handle according to [`AuditHandlePolicy`], and returns a strict
//!   `<= 6,144 B` (`MAX_MCP_AUDIT_SUMMARY_BYTES`) [`McpAuditExecutiveSummaryResponse`] with a
//!   populated-only `drill_down` map inline.

use crate::compaction::{
    MAX_MCP_AUDIT_SUMMARY_BYTES, MAX_MCP_CONSTRUCT_AUDIT_BYTES, normalize_mcp_json_floats,
    wrap_lossless_tool_call_response,
};
use crate::handle_store::{AuditHandlePolicy, AuditReportHandleId};
#[cfg(test)]
use pvault_audit::AuditDetailLevel;
use pvault_audit::{
    AuditChecksSummaryDto, AuditIssueCode, AuditIssueSeverity, AuditSkippedCode,
    ConstructAuditReportDto, ConstructNoveltyStatus, SkippedCheckDto,
};
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructPreFlightStatus};
use pvault_core::dna::DnaEditReason;
use pvault_core::epistasis::{
    BatchLeaderboardMeta, BatchVariantStatus, MutationalEffectClass, WindowedDmsReport,
};
use pvault_core::types::ConstructPos1;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_SUMMARY_HEADER_CHARS: usize = 64;
const MAX_SUMMARY_LEADERBOARD_LABEL_CHARS: usize = 48;
const MAX_SUMMARY_INLINE_LEADERBOARD_ROWS: usize = 64;
const MAX_CHAIN_TOP_ISSUE_CODES: usize = 4;
const MAX_REPORT_TOP_ISSUE_CODES: usize = 12;

static SPILL_SEQ: AtomicU64 = AtomicU64::new(1);

use pvault_core::wire::serde_skip::{is_false, is_zero_u16, is_zero_usize};

/// Closed 1-byte explanation for why `pvault_evaluate_construct` emitted an inline Executive Summary.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AuditSummaryReason {
    RequestedSummary = 1,
    PayloadExceededBudget = 2,
}

const _: () = assert!(core::mem::size_of::<AuditSummaryReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditSummaryReason>>() == 1);

/// Exact severity count rollup emitted on [`McpAuditExecutiveSummaryResponse`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AuditSummaryCountsDto {
    #[serde(rename = "error_count")]
    pub(crate) errors: usize,
    #[serde(rename = "warning_count")]
    pub(crate) warnings: usize,
    #[serde(rename = "info_count")]
    pub(crate) info: usize,
    #[serde(rename = "pass_count")]
    pub(crate) passed: usize,
    #[serde(rename = "skipped_count")]
    pub(crate) skipped: usize,
}

/// Compact 1-line per-chain overview emitted on [`McpAuditExecutiveSummaryResponse`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AuditChainSummaryDto {
    pub(crate) chain_id: u32,
    pub(crate) header: String,
    pub(crate) seq_len: usize,
    pub(crate) status: ConstructPreFlightStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) identical_to_chain_id: Option<u32>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) issue_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) primary_template: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_issue_codes: Vec<AuditIssueCode>,
}

/// Lossless inline MCP response flattening the single-source canonical [`ConstructAuditReportDto`].
#[derive(Clone, Debug, Serialize)]
pub(crate) struct McpAuditInlineResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cluster_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) report_handle: Option<AuditReportHandleId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) report_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) download_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) report_bytes: Option<usize>,
    #[serde(flatten)]
    pub(crate) report: ConstructAuditReportDto,
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_scored_status(status: &BatchVariantStatus) -> bool {
    matches!(status, BatchVariantStatus::Scored)
}

/// Compact inline leaderboard row emitted inside [`McpAuditExecutiveSummaryResponse`] when a
/// large batch audit spills past `8,192 B` (`INV-MCP-BATCH-LEADERBOARD-DELIVERY-4`, `RM-171`).
///
/// Serialized JSON field names match [`pvault_core::epistasis::ConstructBatchRankEntry`] 1:1
/// (`construct_label`, `composite_score`, `effect_class`, `ultraconserved_violations`) so crossing
/// the `8 KiB` inline cutoff never renames keys.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct CompactBatchRankRowDto {
    pub(crate) rank: u16,
    pub(crate) construct_label: String,
    #[serde(skip_serializing_if = "is_scored_status")]
    pub(crate) status: BatchVariantStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) composite_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) msa_delta_e: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) epistatic_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mpnn_3d_delta_e: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effect_class: Option<MutationalEffectClass>,
    #[serde(skip_serializing_if = "is_zero_u16")]
    pub(crate) ultraconserved_violations: u16,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) unscored_positions: Vec<ConstructPos1>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_defect: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) site: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub(crate) breaks_3d_disulfide: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mpnn_3d_status: Option<pvault_core::epistasis::BatchMpnn3dStatus>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) unmodeled_3d_sites: Vec<ConstructPos1>,
}

/// Compact `<= 6,144 B` Executive Summary emitted when a construct audit exceeds `8,192 B` or
/// `detail == "summary"`, accompanied by lossless spill pointers and a populated-only `drill_down`
/// map (`AUDIT-KI-12`, `INV-MCP-AUDIT-8K-COMPACT-3`).
#[derive(Clone, Debug, Serialize)]
pub(crate) struct McpAuditExecutiveSummaryResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) vault: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cluster_id: Option<u32>,
    pub(crate) summary_reason: AuditSummaryReason,
    pub(crate) status: ConstructPreFlightStatus,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) host: pvault_core::biophysics::ExpressionHost,
    pub(crate) novelty_status: ConstructNoveltyStatus,
    pub(crate) chain_count: usize,
    pub(crate) summary_counts: AuditSummaryCountsDto,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_issue_codes: Vec<AuditIssueCode>,
    pub(crate) chains: Vec<AuditChainSummaryDto>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) omitted_chains_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) batch_leaderboard_meta: Option<BatchLeaderboardMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) batch_leaderboard: Vec<CompactBatchRankRowDto>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) omitted_leaderboard_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dms_window: Option<WindowedDmsReport>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) omitted_dms_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) report_handle: Option<AuditReportHandleId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) report_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) download_url: Option<String>,
    pub(crate) report_bytes: usize,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) drill_down: BTreeMap<String, String>,
}

/// Bounded spill artifacts attached to an executive summary response.
pub(crate) struct AuditSpillPointers {
    pub(crate) report_handle: Option<AuditReportHandleId>,
    pub(crate) report_path: Option<String>,
    pub(crate) download_url: Option<String>,
    pub(crate) report_bytes: usize,
}

/// Default MCP inline wire-trim specification operating exclusively on the cloned MCP inline
/// projection buffer (`INV-MCP-AUDIT-8K-COMPACT-3`, zero mutation of `canonical_raw`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct McpAuditInlineTrimConfig {
    pub(crate) explicit_include_epistasis: bool,
    pub(crate) compact_batch_or_dms_parent: bool,
}

/// Returns `true` iff `entry` is an opt-out `PROSS_RESCUE_SKIPPED` ("not requested") abstention.
///
/// `include_rescue` is intentionally retired from the lean MCP surface (`INV-MCP-LEAN-OPINIONATED-SURFACE-1`),
/// so MCP projections suppress this unrequestable skip while CLI/REST canonical reports retain it.
#[inline]
#[must_use]
pub(crate) fn is_unrequested_pross_rescue_skip(entry: &SkippedCheckDto) -> bool {
    entry.code == AuditSkippedCode::ProssRescueSkipped
        && entry.reason.to_ascii_lowercase().contains("not requested")
}

/// JSON-level counterpart of [`is_unrequested_pross_rescue_skip`] for MCP `resources/read` views.
#[inline]
#[must_use]
pub(crate) fn is_unrequested_pross_rescue_skip_json(entry: &Value) -> bool {
    entry.get("code").and_then(Value::as_str) == Some(AuditSkippedCode::ProssRescueSkipped.as_str())
        && entry
            .get("reason")
            .and_then(Value::as_str)
            .is_some_and(|r| r.to_ascii_lowercase().contains("not requested"))
}

/// Filters unrequested `PROSS_RESCUE_SKIPPED` entries from `checks.skipped` (and `post_crop.checks.skipped`)
/// on an MCP-projected [`ConstructAuditReportDto`], keeping `skipped_count` coherent.
pub(crate) fn strip_unrequested_pross_rescue_skips(report: &mut ConstructAuditReportDto) {
    let before = report.checks.skipped.len();
    report
        .checks
        .skipped
        .retain(|s| !is_unrequested_pross_rescue_skip(s));
    let removed = before.saturating_sub(report.checks.skipped.len());
    report.skipped_count = report.skipped_count.saturating_sub(removed);
    if let Some(ref mut pc) = report.post_crop {
        pc.checks
            .skipped
            .retain(|s| !is_unrequested_pross_rescue_skip(s));
    }
}

#[inline]
#[must_use]
fn has_mcp_visible_checks(checks: &AuditChecksSummaryDto) -> bool {
    !checks.passed.is_empty()
        || !checks.chain_passed.is_empty()
        || checks
            .skipped
            .iter()
            .any(|s| !is_unrequested_pross_rescue_skip(s))
}

/// Applies the default MCP inline wire trim to a cloned [`ConstructAuditReportDto`]:
/// 1. Omits repetitive `checks.chain_passed` and unrequestable MCP `PROSS_RESCUE_SKIPPED` ("not requested")
///    entries (keeping all other `checks.skipped`, `skipped_count`, and `pass_count` coherent).
/// 2. Omits `chains[].epistasis` unless `cfg.explicit_include_epistasis == true`.
/// 3. On batch/DMS calls (`cfg.compact_batch_or_dms_parent`), compacts bulky parent chain
///    sub-objects (`surface_audit`, `buffer_audit`, `cleavage_profile`, `domains`, `cofactors`,
///    `violations`, `post_crop`, etc.) while keeping core parent summary scalars and `primary_template`.
///
/// Returns `true` iff step 3 actually stripped at least one non-empty parent detail section.
pub(crate) fn apply_default_mcp_inline_trim(
    report: &mut ConstructAuditReportDto,
    cfg: McpAuditInlineTrimConfig,
) -> bool {
    report.checks.chain_passed.clear();
    if let Some(ref mut pc) = report.post_crop {
        pc.checks.chain_passed.clear();
    }
    strip_unrequested_pross_rescue_skips(report);
    for ch in &mut report.chains {
        if let Some(ref mut buf) = ch.buffer_audit {
            buf.strip_titration_curves();
        }
        if let Some(ref mut cbuf) = ch.cropped_buffer_audit {
            cbuf.strip_titration_curves();
        }
        if !cfg.explicit_include_epistasis {
            ch.epistasis = None;
        }
    }
    if !cfg.compact_batch_or_dms_parent {
        return false;
    }
    let mut stripped_parent = report.post_crop.take().is_some();
    for ch in &mut report.chains {
        if let Some(surf) = ch.surface_audit.take() {
            if ch.primary_template.is_none() {
                ch.primary_template = surf.template_accession;
            }
            stripped_parent = true;
        }
        stripped_parent |= ch.buffer_audit.take().is_some()
            | ch.cropped_buffer_audit.take().is_some()
            | ch.cleavage_profile.take().is_some()
            | ch.boundary_cap_audit.take().is_some()
            | ch.soluble_core_crop.take().is_some()
            | ch.exact_mass.take().is_some()
            | ch.construct_rescue.take().is_some();
        stripped_parent |= !ch.domains.is_empty()
            | !ch.template_mutations.is_empty()
            | !ch.putative_nglyc_positions.is_empty()
            | !ch.inter_domain_linkers.is_empty()
            | !ch.liability_motifs.is_empty()
            | !ch.compartment_hints.is_empty()
            | !ch.cofactors.is_empty()
            | !ch.violations.is_empty();
        ch.domains.clear();
        ch.template_mutations.clear();
        ch.putative_nglyc_positions.clear();
        ch.inter_domain_linkers.clear();
        ch.liability_motifs.clear();
        ch.compartment_hints.clear();
        ch.cofactors.clear();
        ch.violations.clear();
    }
    stripped_parent
}

/// Builds a deterministic populated-only `drill_down` map of `pvault://audit/@<handle>/*` URIs
/// strictly for sections actually present in `report` (`AUDIT-KI-12`, `INV-MCP-AUDIT-8K-COMPACT-3`).
#[must_use]
pub(crate) fn build_audit_drilldown_map(
    handle: AuditReportHandleId,
    report: &ConstructAuditReportDto,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if report.chains.len() <= 4 {
        for ch in &report.chains {
            map.insert(
                format!("chain/{}", ch.chain_id),
                format!("pvault://audit/@{handle}/chain/{}", ch.chain_id),
            );
        }
    } else {
        map.insert(
            "chain/{chain_id}".to_owned(),
            format!("pvault://audit/@{handle}/chain/{{chain_id}}"),
        );
    }
    if !report.issues.is_empty() || has_mcp_visible_checks(&report.checks) {
        map.insert(
            "issues".to_owned(),
            format!("pvault://audit/@{handle}/issues?offset=0"),
        );
    }
    if report
        .chains
        .iter()
        .any(|c| !c.recommended_variants.is_empty())
    {
        map.insert(
            "variants".to_owned(),
            format!("pvault://audit/@{handle}/variants?offset=0"),
        );
    }
    if report
        .batch_leaderboard
        .as_ref()
        .is_some_and(|v| !v.is_empty())
    {
        map.insert(
            "leaderboard".to_owned(),
            format!("pvault://audit/@{handle}/leaderboard?offset=0"),
        );
    }
    if report.dms_window.is_some() {
        map.insert("dms".to_owned(), format!("pvault://audit/@{handle}/dms"));
    }
    if report.post_crop.is_some() {
        map.insert(
            "post_crop".to_owned(),
            format!("pvault://audit/@{handle}/post_crop"),
        );
    }
    if report.dna.as_ref().is_some_and(|d| {
        d.chains
            .iter()
            .any(|c| c.optimization.is_some() || c.translation.is_some())
    }) {
        map.insert("dna".to_owned(), format!("pvault://audit/@{handle}/dna"));
    }
    map.insert(
        "raw".to_owned(),
        format!("pvault://audit/@{handle}/raw?offset=0"),
    );
    map
}

fn truncate_header_utf8(raw: &str, max_chars: usize) -> String {
    let mut iter = raw.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

fn collect_top_issue_codes(
    report: &ConstructAuditReportDto,
    chain_id: Option<u32>,
    limit: usize,
) -> Vec<AuditIssueCode> {
    let mut codes = Vec::new();
    for sev_filter in [
        AuditIssueSeverity::Error,
        AuditIssueSeverity::Warning,
        AuditIssueSeverity::Info,
    ] {
        for issue in &report.issues {
            if issue.severity != sev_filter {
                continue;
            }
            if let Some(cid) = chain_id
                && !issue.affects_chain(cid)
            {
                continue;
            }
            if !codes.contains(&issue.code) {
                codes.push(issue.code);
                if codes.len() >= limit {
                    return codes;
                }
            }
        }
    }
    codes
}

fn build_chain_summaries(report: &ConstructAuditReportDto) -> Vec<AuditChainSummaryDto> {
    report
        .chains
        .iter()
        .map(|ch| {
            let resolved = report.resolve_chain(ch.chain_id).unwrap_or(ch);
            let issue_count = report
                .issues
                .iter()
                .filter(|i| i.affects_chain(ch.chain_id))
                .count();
            let primary_template = resolved.primary_template.clone().or_else(|| {
                resolved
                    .surface_audit
                    .as_ref()
                    .and_then(|s| s.template_accession.clone())
            });
            AuditChainSummaryDto {
                chain_id: ch.chain_id,
                header: truncate_header_utf8(&ch.header, MAX_SUMMARY_HEADER_CHARS),
                seq_len: ch.seq_len,
                status: ch.status,
                identical_to_chain_id: ch.identical_to_chain_id,
                issue_count,
                primary_template,
                top_issue_codes: collect_top_issue_codes(
                    report,
                    Some(ch.chain_id),
                    MAX_CHAIN_TOP_ISSUE_CODES,
                ),
            }
        })
        .collect()
}

fn build_compact_leaderboard_rows(
    report: &ConstructAuditReportDto,
) -> (Vec<CompactBatchRankRowDto>, usize) {
    let Some(entries) = report.batch_leaderboard.as_deref() else {
        return (Vec::new(), 0);
    };
    let take_n = entries.len().min(MAX_SUMMARY_INLINE_LEADERBOARD_ROWS);
    let omitted = entries.len().saturating_sub(take_n);
    let rows = entries
        .iter()
        .take(take_n)
        .map(|entry| CompactBatchRankRowDto {
            rank: entry.rank,
            construct_label: truncate_header_utf8(
                &entry.construct_label,
                MAX_SUMMARY_LEADERBOARD_LABEL_CHARS,
            ),
            status: entry.status,
            composite_score: entry.composite_score,
            msa_delta_e: entry.msa_delta_e,
            epistatic_penalty: entry.epistatic_penalty,
            mpnn_3d_delta_e: entry.mpnn_3d_delta_e,
            effect_class: entry.effect_class,
            ultraconserved_violations: entry.ultraconserved_violations,
            unscored_positions: entry.unscored_positions.clone(),
            top_defect: entry.top_defect.clone(),
            site: entry.site.clone(),
            breaks_3d_disulfide: entry.breaks_3d_disulfide,
            mpnn_3d_status: entry.mpnn_3d_status,
            unmodeled_3d_sites: entry.unmodeled_3d_sites.clone(),
        })
        .collect();
    (rows, omitted)
}

fn trim_one_executive_summary_entry(summary: &mut McpAuditExecutiveSummaryResponse) -> bool {
    if let Some(ref mut dms) = summary.dms_window {
        if dms.top_double_mutants.pop().is_some() {
            summary.omitted_dms_count = summary.omitted_dms_count.saturating_add(1);
            return true;
        }
        if dms.top_single_mutants.pop().is_some() {
            summary.omitted_dms_count = summary.omitted_dms_count.saturating_add(1);
            return true;
        }
        summary.dms_window = None;
        return true;
    }
    if summary.batch_leaderboard.pop().is_some() {
        summary.omitted_leaderboard_count = summary.omitted_leaderboard_count.saturating_add(1);
        return true;
    }
    if summary.chains.pop().is_some() {
        summary.omitted_chains_count = summary.omitted_chains_count.saturating_add(1);
        return true;
    }
    summary.top_issue_codes.pop().is_some()
}

/// Constructs an [`McpAuditExecutiveSummaryResponse`] guaranteed to serialize strictly
/// `<= MAX_MCP_AUDIT_SUMMARY_BYTES` (`<= 6,144 B`) inside its JSON-RPC tool envelope, preserving
/// top `batch_leaderboard` / `dms_window` rows, top issues, and populated-only `drill_down` URIs.
pub(crate) fn build_executive_summary_under_budget(
    report: &ConstructAuditReportDto,
    cluster_id: Option<u32>,
    summary_reason: AuditSummaryReason,
    spill: AuditSpillPointers,
    req_id: &Value,
) -> anyhow::Result<Value> {
    let (batch_leaderboard, omitted_leaderboard_count) = build_compact_leaderboard_rows(report);
    let drill_down = spill
        .report_handle
        .map_or_else(BTreeMap::new, |h| build_audit_drilldown_map(h, report));
    let unrequested_pross_skips = report
        .checks
        .skipped
        .iter()
        .filter(|s| is_unrequested_pross_rescue_skip(s))
        .count();
    let mcp_skipped_count = report.skipped_count.saturating_sub(unrequested_pross_skips);
    let mut summary = McpAuditExecutiveSummaryResponse {
        vault: report.vault.clone(),
        cluster_id,
        summary_reason,
        status: report.status,
        intent: report.intent,
        host: report.host,
        novelty_status: report.novelty_status,
        chain_count: report.chains.len(),
        summary_counts: AuditSummaryCountsDto {
            errors: report.error_count,
            warnings: report.warning_count,
            info: report.info_count,
            passed: report.pass_count,
            skipped: mcp_skipped_count,
        },
        top_issue_codes: collect_top_issue_codes(report, None, MAX_REPORT_TOP_ISSUE_CODES),
        chains: build_chain_summaries(report),
        omitted_chains_count: 0,
        batch_leaderboard_meta: report.batch_leaderboard_meta.clone(),
        batch_leaderboard,
        omitted_leaderboard_count,
        dms_window: report.dms_window.clone(),
        omitted_dms_count: 0,
        report_handle: spill.report_handle,
        report_path: spill.report_path,
        download_url: spill.download_url,
        report_bytes: spill.report_bytes,
        drill_down,
    };

    loop {
        let mut val = serde_json::to_value(&summary)?;
        normalize_mcp_json_floats(&mut val);
        if wrap_lossless_tool_call_response(
            req_id.clone(),
            val.clone(),
            MAX_MCP_AUDIT_SUMMARY_BYTES,
        )?
        .is_some()
        {
            return Ok(val);
        }
        if !trim_one_executive_summary_entry(&mut summary) {
            return Ok(val);
        }
    }
}

/// Serializes `inline_resp` with normalized IEEE-754 `f32` floats into compact UTF-8 JSON.
pub(crate) fn serialize_normalized_audit_json(
    inline_resp: &McpAuditInlineResponse,
) -> anyhow::Result<(Value, String)> {
    let mut val = serde_json::to_value(inline_resp)?;
    normalize_mcp_json_floats(&mut val);
    let raw = serde_json::to_string(&val)?;
    Ok((val, raw))
}

fn ensure_private_spill_dir() -> anyhow::Result<PathBuf> {
    let dir = std::env::temp_dir().join("pvault-audit-reports");
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(dir)
}

/// Atomically writes a full untouched Construct Audit JSON report via `.tmp.<pid>.<seq>` + rename.
///
/// When `explicit_path` is `Some`, writes to that exact path (creating parent directories as
/// needed). When `None`, writes into `std::env::temp_dir()/pvault-audit-reports/` (`0700` on Unix).
pub(crate) fn write_atomic_audit_report_file(
    explicit_path: Option<&str>,
    bytes: &[u8],
) -> anyhow::Result<String> {
    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let (target_path, tmp_path) = if let Some(raw) = explicit_path {
        let p = PathBuf::from(raw);
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file_name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("audit_report.json");
        let tmp_name = format!(".tmp.{file_name}.{pid}.{seq}");
        let tmp = if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            parent.join(tmp_name)
        } else {
            Path::new(&tmp_name).to_path_buf()
        };
        (p, tmp)
    } else {
        let dir = ensure_private_spill_dir()?;
        let target = dir.join(format!("audit-{pid}-{seq}.json"));
        let tmp = dir.join(format!(".tmp.audit-{pid}-{seq}.json"));
        (target, tmp)
    };
    std::fs::write(&tmp_path, bytes)?;
    if let Err(err) = std::fs::rename(&tmp_path, &target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(target_path.display().to_string())
}

/// Outcome of the 2-mode `<= 8,192 B` framing decision for `pvault_evaluate_construct`.
#[cfg(test)]
pub(crate) enum AuditWireDecision {
    /// Serialized response fits `<= 8,192 B`; return verbatim.
    InlineUntouched(Value),
    /// Payload exceeded `8,192 B` or `detail == "summary"`; spill full JSON and emit `<= 6,144 B` summary.
    NeedsSpillAndSummary {
        reason: AuditSummaryReason,
        raw_json: Arc<str>,
    },
}

/// Strict `<= 8,192 B` (`INV-MCP-AUDIT-8K-COMPACT-3`, `INV-5.1`) inclusive ceiling for DNA-bearing
/// inline audit frames.
pub(crate) const MAX_MCP_DNA_INLINE_BYTES: usize = MAX_MCP_CONSTRUCT_AUDIT_BYTES;

/// Strict `<= 8,192 B` (`INV-MCP-AUDIT-8K-COMPACT-3`, `INV-5.1`) inclusive ceiling for Bayesian
/// glass-box evidence-bearing inline audit frames.
pub(crate) const MAX_MCP_EVIDENCE_INLINE_BYTES: usize = MAX_MCP_CONSTRUCT_AUDIT_BYTES;

/// Typed `pvault_evaluate_construct` wire payload so `McpServer::handle_tools_call` enforces the
/// strict `<= 6,144 B` (`MAX_MCP_AUDIT_SUMMARY_BYTES`) envelope budget on Executive Summaries and
/// `<= 8,192 B` (`MAX_MCP_CONSTRUCT_AUDIT_BYTES`) on inline reports (`INV-MCP-AUDIT-8K-COMPACT-3`,
/// `INV-5.1`).
pub(crate) enum ConstructAuditWirePayload {
    Inline(Value),
    InlineDnaBounded(Value),
    InlineEvidenceTrimmed(Value),
    ExecutiveSummary(Value),
}

impl ConstructAuditWirePayload {
    #[must_use]
    pub(crate) const fn max_envelope_bytes(&self) -> usize {
        match self {
            Self::Inline(_) => MAX_MCP_CONSTRUCT_AUDIT_BYTES,
            Self::InlineDnaBounded(_) => MAX_MCP_DNA_INLINE_BYTES,
            Self::InlineEvidenceTrimmed(_) => MAX_MCP_EVIDENCE_INLINE_BYTES,
            Self::ExecutiveSummary(_) => MAX_MCP_AUDIT_SUMMARY_BYTES,
        }
    }

    #[must_use]
    pub(crate) fn into_value(self) -> Value {
        match self {
            Self::Inline(v)
            | Self::InlineDnaBounded(v)
            | Self::InlineEvidenceTrimmed(v)
            | Self::ExecutiveSummary(v) => v,
        }
    }
}

/// Returns `true` iff any raw or post-crop issue carries glass-box `evidence_terms`.
#[must_use]
pub(crate) fn report_has_evidence_terms(report: &ConstructAuditReportDto) -> bool {
    report.issues.iter().any(|i| !i.evidence_terms.is_empty())
        || report
            .post_crop
            .as_ref()
            .is_some_and(|pc| pc.issues.iter().any(|i| !i.evidence_terms.is_empty()))
}

/// Stage-1 MCP compaction (`INV-5.1` / `RM-128` Phase 2B): strips `evidence_terms` FIRST across raw
/// and post-crop issues while preserving every issue and calibrated `posterior_probability` intact
/// inline. Returns the total number of evidence terms removed (`0` if none were present).
pub(crate) fn strip_evidence_terms_for_inline_budget(
    report: &mut ConstructAuditReportDto,
) -> usize {
    let mut removed = 0usize;
    for issue in &mut report.issues {
        removed = removed.saturating_add(issue.evidence_terms.len());
        issue.evidence_terms.clear();
    }
    if let Some(ref mut pc) = report.post_crop {
        for issue in &mut pc.issues {
            removed = removed.saturating_add(issue.evidence_terms.len());
            issue.evidence_terms.clear();
        }
    }
    removed
}

/// Stage-3 MCP compaction (`INV-EXACT-MASS-MCP-BUDGET-2`, `INV-5.1`): strips `chains[].exact_mass`
/// only after Stage-1 (`evidence_terms`) and Stage-2a/2b (`dna`) compaction still exceed budget,
/// preserving full `exact_mass` in the spilled report and `pvault://audit/@a_xxxx/chain/{id}`.
pub(crate) fn strip_exact_mass_for_inline_budget(report: &mut ConstructAuditReportDto) -> usize {
    let mut removed = 0usize;
    for chain in &mut report.chains {
        if chain.exact_mass.take().is_some() {
            removed = removed.saturating_add(1);
        }
    }
    removed
}

fn format_dna_edits_summary(edits: &[pvault_core::dna::DnaEditSpanDto]) -> Option<String> {
    const LABELS: [(DnaEditReason, &str); 7] = [
        (DnaEditReason::RareCodon, "rare_codon"),
        (DnaEditReason::RestrictionSite, "restriction_site"),
        (DnaEditReason::CrypticRbsOrSplice, "cryptic_rbs_or_splice"),
        (DnaEditReason::SynthesisHazard, "synthesis_hazard"),
        (DnaEditReason::RescueMutation, "rescue_mutation"),
        (DnaEditReason::CodonUsageUpgrade, "codon_usage_upgrade"),
        (DnaEditReason::UnresolvedHazard, "unresolved_hazard"),
    ];
    if edits.is_empty() {
        return None;
    }
    let mut counts = [0usize; 7];
    for edit in edits {
        for (slot, (reason, _)) in LABELS.iter().enumerate() {
            if edit.reason == *reason {
                counts[slot] = counts[slot].saturating_add(1);
                break;
            }
        }
    }
    let parts: Vec<String> = LABELS
        .iter()
        .enumerate()
        .filter(|&(slot, _)| counts[slot] > 0)
        .map(|(slot, (_, lbl))| format!("{lbl}:{}", counts[slot]))
        .collect();
    Some(format!("{} edits ({})", edits.len(), parts.join(", ")))
}

/// Stage-2a DNA inline compaction (`INV-DNA-MCP-BUDGET-5`, `INV-5.1`): replaces verbose `edits[]`
/// with a compact category `edits_summary` FIRST while preserving `optimized_dna` inline.
/// Returns the number of edits compacted (`0` if `edits[]` was already empty).
pub(crate) fn compact_dna_edits_for_inline_budget(
    report: &mut ConstructAuditReportDto,
    dna_resource_uri: Option<String>,
) -> usize {
    let Some(ref mut dna_sec) = report.dna else {
        return 0;
    };
    let mut removed = 0usize;
    for ch in &mut dna_sec.chains {
        if let Some(ref mut opt) = ch.optimization
            && !opt.edits.is_empty()
        {
            removed = removed.saturating_add(opt.edits.len());
            if opt.edits_summary.is_none() {
                opt.edits_summary = format_dna_edits_summary(&opt.edits);
            }
            opt.edits.clear();
        }
    }
    if removed > 0 && dna_sec.dna_resource_uri.is_none() {
        dna_sec.dna_resource_uri = dna_resource_uri;
    }
    removed
}

/// Stage-2b DNA compaction (`INV-DNA-MCP-BUDGET-5`): spills bulky raw DNA strings alongside
/// verbose `edits[]` after lossless persistence when Stage-2a edit summarization alone does not fit.
pub(crate) fn compact_dna_report_for_inline_budget(
    report: &mut ConstructAuditReportDto,
    dna_resource_uri: Option<String>,
) {
    let _ = compact_dna_edits_for_inline_budget(report, dna_resource_uri.clone());
    let Some(ref mut dna_sec) = report.dna else {
        return;
    };
    dna_sec.dna_resource_uri = dna_resource_uri;
    for ch in &mut dna_sec.chains {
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

/// Decides whether `inline_resp` can be returned untouched under its active `<= 8,192 B` envelope
/// ceiling (`MAX_MCP_CONSTRUCT_AUDIT_BYTES`) or must spill (`INV-MCP-AUDIT-8K-COMPACT-3`,
/// `INV-DNA-MCP-BUDGET-5`, `INV-5.1`).
#[cfg(test)]
pub(crate) fn evaluate_inline_or_spill(
    inline_resp: &McpAuditInlineResponse,
    requested_detail: AuditDetailLevel,
    req_id: &Value,
) -> anyhow::Result<AuditWireDecision> {
    let (inline_val, raw_json) = serialize_normalized_audit_json(inline_resp)?;
    if requested_detail == AuditDetailLevel::Summary {
        return Ok(AuditWireDecision::NeedsSpillAndSummary {
            reason: AuditSummaryReason::RequestedSummary,
            raw_json: Arc::from(raw_json),
        });
    }
    let inline_budget =
        if inline_resp.report.dna.is_some() || report_has_evidence_terms(&inline_resp.report) {
            MAX_MCP_EVIDENCE_INLINE_BYTES
        } else {
            MAX_MCP_CONSTRUCT_AUDIT_BYTES
        };
    if wrap_lossless_tool_call_response(req_id.clone(), inline_val.clone(), inline_budget)?
        .is_some()
    {
        return Ok(AuditWireDecision::InlineUntouched(inline_val));
    }
    Ok(AuditWireDecision::NeedsSpillAndSummary {
        reason: AuditSummaryReason::PayloadExceededBudget,
        raw_json: Arc::from(raw_json),
    })
}

/// Registers `raw_json` in `audit_handles` according to `policy` (`Sequential` under `Enabled`,
/// 64-bit CSPRNG `RandomCapability` under `RandomCapability`, `None` under `Disabled`).
pub(crate) fn maybe_register_audit_handle(
    policy: AuditHandlePolicy,
    store: &mut crate::handle_store::AuditReportStore,
    report: &ConstructAuditReportDto,
    cluster_id: Option<u32>,
    raw_json: Arc<str>,
) -> Option<AuditReportHandleId> {
    store.insert_with_policy(
        policy,
        report.vault.clone(),
        cluster_id,
        report.chains.len(),
        report.status.as_str().to_owned(),
        raw_json,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle_store::AuditReportStore;
    use pvault_audit::{AuditIssueDto, ChainViabilityDto};
    use serde_json::json;

    fn make_synthetic_report(
        num_chains: usize,
        message_pad_bytes: usize,
    ) -> ConstructAuditReportDto {
        let mut chains = Vec::with_capacity(num_chains);
        let mut issues = Vec::new();
        for idx in 0..num_chains {
            let cid = u32::try_from(idx + 1).expect("chain id");
            chains.push(ChainViabilityDto {
                chain_id: cid,
                identical_to_chain_id: None,
                header: format!("CHAIN_{cid}_{}", "X".repeat(80)),
                seq_len: 250,
                matched_accession: Some(format!("P{cid:05}")),
                matched_seq_id: Some(cid),
                cluster_id: Some(10),
                family_name: Some("TestFam".to_owned()),
                neff: Some(42.0),
                homolog_count: 100,
                has_signal_peptide: false,
                signal_peptide_cleavage_pos: None,
                tm_helices: 0,
                coiled_coils: 0,
                longest_idr: 0,
                max_hydro_19: Some(0.5),
                gravy: Some(-0.2),
                cys_count: 2,
                aliphatic_index: Some(82.0),
                net_charge_ph74: Some(-3.0),
                protein_sol_score: Some(0.62),
                primary_template: Some("1ABC_A".to_owned()),
                status: ConstructPreFlightStatus::Warning,
                liability_motifs: Vec::new(),
                compartment_hints: Vec::new(),
                cofactors: Vec::new(),
                cleavage_profile: None,
                exact_mass: None,
                buffer_audit: None,
                cropped_buffer_audit: None,
                boundary_cap_audit: None,
                soluble_core_crop: None,
                domains: Vec::new(),
                template_mutations: Vec::new(),
                putative_nglyc_positions: Vec::new(),
                inter_domain_linkers: Vec::new(),
                recommended_variants: Vec::new(),
                violations: Vec::new(),
                construct_fitness: None,
                surface_audit: None,
                construct_rescue: None,
                epistasis_gating_mode: None,
                epistasis: None,
            });
            issues.push(AuditIssueDto::for_chain(
                cid,
                AuditIssueSeverity::Warning,
                None,
                AuditIssueCode::IsoelectricCrashPh74,
                format!(
                    "Chain #{cid} pH 7.4 crash {}",
                    "a".repeat(message_pad_bytes)
                ),
            ));
        }
        ConstructAuditReportDto {
            vault: Some("sprot2503".to_owned()),
            status: ConstructPreFlightStatus::Warning,
            error_count: 0,
            warning_count: issues.len(),
            info_count: 0,
            skipped_count: 0,
            pass_count: 0,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: pvault_core::biophysics::ExpressionHost::Auto,
            novelty_status: ConstructNoveltyStatus::None,
            paired_species_count: 0,
            operon_pair_count: 0,
            compartment_conflict: false,
            compartment_summary: String::new(),
            cofactors: Vec::new(),
            shared_pdb_assemblies: Vec::new(),
            issues,
            checks: pvault_audit::AuditChecksSummaryDto::default(),
            post_crop: None,
            chains,
            batch_leaderboard_meta: None,
            batch_leaderboard: None,
            dms_window: None,
            dna: None,
        }
    }

    #[test]
    fn small_report_passes_through_100_percent_untouched_under_24k() {
        let rep = make_synthetic_report(2, 32);
        let inline = McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            report: rep,
        };
        let decision = evaluate_inline_or_spill(&inline, AuditDetailLevel::Standard, &json!(1))
            .expect("decision");
        match decision {
            AuditWireDecision::InlineUntouched(val) => {
                assert_eq!(val["chains"].as_array().expect("chains").len(), 2);
                assert_eq!(val["issues"].as_array().expect("issues").len(), 2);
                let frame =
                    wrap_lossless_tool_call_response(json!(1), val, MAX_MCP_CONSTRUCT_AUDIT_BYTES)
                        .expect("wrap")
                        .expect("fits <= 24 KiB");
                assert!(frame.len() <= MAX_MCP_CONSTRUCT_AUDIT_BYTES);
            }
            AuditWireDecision::NeedsSpillAndSummary { .. } => {
                panic!("small 2-chain report must fit untouched <= 24 KiB");
            }
        }
    }

    #[test]
    fn oversized_16_chain_report_spills_to_under_8k_executive_summary() {
        let rep = make_synthetic_report(16, 2_000);
        let inline = McpAuditInlineResponse {
            cluster_id: None,
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            report: rep.clone(),
        };
        let decision = evaluate_inline_or_spill(&inline, AuditDetailLevel::Standard, &json!(2))
            .expect("decision");
        let (reason, raw_json) = match decision {
            AuditWireDecision::NeedsSpillAndSummary { reason, raw_json } => (reason, raw_json),
            AuditWireDecision::InlineUntouched(_) => panic!("expected spill above 24 KiB"),
        };
        assert_eq!(reason, AuditSummaryReason::PayloadExceededBudget);
        assert!(raw_json.len() > MAX_MCP_CONSTRUCT_AUDIT_BYTES);

        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            None,
            Arc::clone(&raw_json),
        )
        .expect("handle registered");
        let summary_val = build_executive_summary_under_budget(
            &rep,
            None,
            reason,
            AuditSpillPointers {
                report_handle: Some(handle),
                report_path: Some("/tmp/example/audit.json".to_owned()),
                download_url: None,
                report_bytes: raw_json.len(),
            },
            &json!(2),
        )
        .expect("summary");
        let wrapped = wrap_lossless_tool_call_response(
            json!(2),
            summary_val.clone(),
            MAX_MCP_AUDIT_SUMMARY_BYTES,
        )
        .expect("wrap")
        .expect("summary must fit <= 6 KiB");
        assert!(wrapped.len() <= MAX_MCP_AUDIT_SUMMARY_BYTES);
        assert_eq!(summary_val["chain_count"], json!(16));
        assert_eq!(summary_val["report_handle"], json!(handle.to_string()));
        assert_eq!(summary_val["report_bytes"], json!(raw_json.len()));
        let drill_map = summary_val["drill_down"]
            .as_object()
            .expect("populated-only drill_down map");
        assert!(drill_map.contains_key("chain/{chain_id}"));
        assert!(drill_map.contains_key("issues"));
        assert!(drill_map.contains_key("raw"));
        assert!(!drill_map.contains_key("dna"));
        assert!(!drill_map.contains_key("leaderboard"));
        assert!(!drill_map.contains_key("post_crop"));
        assert!(!drill_map.contains_key("variants"));
    }

    #[test]
    fn disabled_audit_handle_policy_never_mints_handle() {
        let rep = make_synthetic_report(1, 32);
        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Disabled,
            &mut store,
            &rep,
            None,
            Arc::from("{}"),
        );
        assert!(handle.is_none());
        assert!(store.is_empty());
    }

    fn make_evidence_bloated_report(num_issues: usize) -> ConstructAuditReportDto {
        use pvault_core::biophysics::{CalibratedDiagnosticEvidence, DiagnosticEvidenceTermDto};

        let mut rep = make_synthetic_report(2, 24);
        rep.issues.clear();
        for idx in 0..num_issues {
            let cid = u32::try_from((idx % 2) + 1).expect("cid");
            let terms: Vec<DiagnosticEvidenceTermDto> = (0..4)
                .map(|t| DiagnosticEvidenceTermDto {
                    source: format!("term_src_{t}"),
                    delta_log_odds: 1.25 - 0.2 * (t as f32),
                    detail: format!(
                        "Calibrated evidence contribution #{t} for issue {idx}: {}",
                        "x".repeat(120)
                    ),
                })
                .collect();
            rep.issues.push(
                AuditIssueDto::for_chain(
                    cid,
                    AuditIssueSeverity::Warning,
                    None,
                    AuditIssueCode::TmInCytosolic,
                    format!("Predicted TM helix #{idx} detected in cytosolic intent."),
                )
                .with_calibrated_evidence(CalibratedDiagnosticEvidence {
                    posterior_probability: Some(0.94),
                    evidence_terms: terms,
                }),
            );
        }
        rep.warning_count = rep.issues.len();
        rep
    }

    #[test]
    fn stage1_evidence_compaction_strips_evidence_terms_first_preserving_posterior_under_16k_and_drilldown()
     {
        let rep = make_evidence_bloated_report(12);
        assert!(report_has_evidence_terms(&rep));

        let inline = McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            report: rep.clone(),
        };
        let decision = evaluate_inline_or_spill(&inline, AuditDetailLevel::Standard, &json!(7))
            .expect("decision");
        let (reason, raw_json) = match decision {
            AuditWireDecision::NeedsSpillAndSummary { reason, raw_json } => (reason, raw_json),
            AuditWireDecision::InlineUntouched(_) => {
                panic!("evidence-bloated report must trigger Stage-1 spill past 8,192 B");
            }
        };
        assert_eq!(reason, AuditSummaryReason::PayloadExceededBudget);

        // Register full untouched report in AuditReportStore for drill-down verification
        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            Some(10),
            Arc::clone(&raw_json),
        )
        .expect("handle registered");

        // Apply Stage-1 compaction AFTER attaching spill pointers (exact delivery order)
        let mut compacted = inline.clone();
        compacted.report_handle = Some(handle);
        compacted.report_path = Some("/tmp/example/audit-stage1.json".to_owned());
        compacted.report_bytes = Some(raw_json.len());
        let stripped = strip_evidence_terms_for_inline_budget(&mut compacted.report);
        assert_eq!(stripped, 48);
        assert!(!report_has_evidence_terms(&compacted.report));

        let (stage1_val, _) =
            serialize_normalized_audit_json(&compacted).expect("serialize stage1");
        let wrapped = wrap_lossless_tool_call_response(
            json!(7),
            stage1_val.clone(),
            MAX_MCP_EVIDENCE_INLINE_BYTES,
        )
        .expect("wrap")
        .expect("Stage-1 evidence-trimmed payload must fit <= 8,192 B");
        assert!(
            wrapped.len() <= MAX_MCP_EVIDENCE_INLINE_BYTES,
            "Stage-1 MCP frame {} B must remain <= {} B",
            wrapped.len(),
            MAX_MCP_EVIDENCE_INLINE_BYTES
        );

        // All 12 issues and calibrated posterior_probability remain 100% intact inline!
        let inline_issues = stage1_val["issues"].as_array().expect("inline issues");
        assert_eq!(inline_issues.len(), 12);
        for iss in inline_issues {
            assert_eq!(iss["posterior_probability"], json!(0.94));
            assert!(
                iss.get("evidence_terms").is_none(),
                "Stage-1 must strip evidence_terms inline"
            );
        }

        // Meanwhile, `pvault://audit/@a_xxxx/issues` drill-down preserves full `evidence_terms` 100% intact!
        let drill_uri = format!("pvault://audit/@{handle}/issues?limit=5");
        let drill_res = crate::resources::read_audit_resource_payload(&mut store, &drill_uri)
            .expect("drill-down issues resource");
        let drill_text = drill_res["contents"][0]["text"].as_str().expect("text");
        let drill_json: Value = serde_json::from_str(drill_text).expect("parse drilldown");
        let drill_issues = drill_json["issues"].as_array().expect("drill issues");
        assert_eq!(drill_issues.len(), 5);
        for iss in drill_issues {
            assert_eq!(iss["posterior_probability"], json!(0.94));
            assert_eq!(
                iss["evidence_terms"].as_array().expect("terms").len(),
                4,
                "Full evidence_terms must remain 100% intact in pvault://audit/@a_xxxx/issues drill-down"
            );
        }

        // `tools/list` schema discovery stays strictly < 12,288 B
        let tools_bytes = serde_json::to_vec(&crate::list_tools_payload())
            .expect("serialize tools/list")
            .len();
        assert!(
            tools_bytes < 12_288,
            "tools/list payload ({tools_bytes} B) must remain < 12,288 B"
        );
    }

    #[test]
    fn summary_detail_never_runs_stage1_inline_and_tools_list_stays_under_12k() {
        let mut rep = make_synthetic_report(1, 24);
        rep.issues[0].posterior_probability = Some(0.88);
        rep.issues[0].evidence_terms = vec![pvault_core::biophysics::DiagnosticEvidenceTermDto {
            source: "signalp_hmm".to_owned(),
            delta_log_odds: 2.15,
            detail: "SignalP leader".to_owned(),
        }];
        let inline = McpAuditInlineResponse {
            cluster_id: Some(1),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            report: rep,
        };
        let decision = evaluate_inline_or_spill(&inline, AuditDetailLevel::Summary, &json!(9))
            .expect("summary decision");
        match decision {
            AuditWireDecision::NeedsSpillAndSummary { reason, .. } => {
                assert_eq!(reason, AuditSummaryReason::RequestedSummary);
            }
            AuditWireDecision::InlineUntouched(_) => {
                panic!("detail=summary must never return inline untouched");
            }
        }
    }

    #[test]
    fn exact_mass_preserves_f64_sub_mda_precision_and_compacts_only_at_stage3() {
        use pvault_core::biophysics::{ConstructExactMassProfileDto, ExactMassSummaryDto};

        let sample_mass = ConstructExactMassProfileDto {
            expressed: ExactMassSummaryDto {
                monoisotopic_da: 8559.6167,
                average_da: 8564.8448,
                formula: "C378H629N105O118S".to_owned(),
            },
            mature_reduced: None,
            mature_oxidized: None,
            disulfide_bonds: 0,
            met1_excised_mono_da: Some(8428.5762),
            met1_excised_avg_da: Some(8433.6492),
            pyroglu_mono_da: None,
            pyroglu_avg_da: None,
            interchain_disulfide_mass_note: None,
        };

        // 1. Sub-mDa precision survives MCP JSON float normalization verbatim.
        let mut rep_val = serde_json::to_value(&sample_mass).expect("serialize mass");
        crate::compaction::normalize_mcp_json_floats(&mut rep_val);
        assert_eq!(rep_val["expressed"]["monoisotopic_da"], json!(8559.6167));
        assert_eq!(rep_val["met1_excised_mono_da"], json!(8428.5762));

        // 2. Stage-3 strips exact_mass from inline report while leaving spilled chain drill-down lossless.
        let mut rep = make_synthetic_report(2, 2);
        for ch in &mut rep.chains {
            ch.exact_mass = Some(sample_mass.clone());
        }
        let raw_json: Arc<str> = Arc::from(serde_json::to_string(&rep).expect("serialize full"));
        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            Some(10),
            raw_json,
        )
        .expect("handle registered");

        let mut stripped_rep = rep.clone();
        assert_eq!(strip_exact_mass_for_inline_budget(&mut stripped_rep), 2);
        assert!(stripped_rep.chains.iter().all(|c| c.exact_mass.is_none()));
        assert_eq!(strip_exact_mass_for_inline_budget(&mut stripped_rep), 0);

        let drill = crate::resources::read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/chain/1"),
        )
        .expect("chain 1 drill-down");
        let drill_json: Value =
            serde_json::from_str(drill["contents"][0]["text"].as_str().expect("text"))
                .expect("parse chain drill-down");
        assert_eq!(
            drill_json["chain"]["exact_mass"]["expressed"]["monoisotopic_da"],
            json!(8559.6167)
        );
        assert_eq!(
            drill_json["chain"]["exact_mass"]["expressed"]["formula"],
            json!("C378H629N105O118S")
        );

        // 3. Summary detail level strips exact_mass from chains.
        let mut sum_rep = rep;
        pvault_audit::project_report_for_detail(&mut sum_rep, AuditDetailLevel::Summary, false);
        assert!(sum_rep.chains.iter().all(|c| c.exact_mass.is_none()));
    }

    #[test]
    fn mcp_executive_summary_surfaces_dna_optimization_skipped_and_omits_empty_dna_drilldown() {
        let mut rep = make_synthetic_report(1, 0);
        rep.status = ConstructPreFlightStatus::Warning;
        rep.warning_count = 1;
        rep.chains[0].status = ConstructPreFlightStatus::Warning;
        rep.issues.push(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::DnaOptimizationSkipped,
            "Codon optimization skipped for chain 'GPX4' (#1): Cannot codon-optimize non-canonical residue 'U' at position 46".to_owned(),
        ));
        rep.dna = Some(pvault_audit::ConstructDnaReportDto {
            input_mode: pvault_core::dna::DnaInputMode::Off,
            chains: vec![pvault_audit::ChainDnaReportDto {
                chain_id: 1,
                header: "GPX4".to_owned(),
                translation: None,
                optimization: None,
                skipped_reason: Some(
                    "Cannot codon-optimize non-canonical residue 'U' at position 46".to_owned(),
                ),
            }],
            dna_resource_uri: None,
        });

        let handle = AuditReportHandleId::new(7).expect("handle");
        let drill = build_audit_drilldown_map(handle, &rep);
        assert!(
            !drill.contains_key("dna"),
            "Skipped-only DNA section with no optimization or translation must not emit drill_down['dna']: {drill:?}"
        );

        let summary_val = build_executive_summary_under_budget(
            &rep,
            None,
            AuditSummaryReason::PayloadExceededBudget,
            AuditSpillPointers {
                report_handle: Some(handle),
                report_path: None,
                download_url: None,
                report_bytes: 25_000,
            },
            &json!(1),
        )
        .expect("executive summary");
        assert_eq!(summary_val["status"], json!("warning"));
        assert_eq!(summary_val["summary_counts"]["warning_count"], json!(1));
        assert!(
            summary_val["top_issue_codes"]
                .as_array()
                .expect("top_issue_codes")
                .contains(&json!("DNA_OPTIMIZATION_SKIPPED")),
            "Executive summary must surface DNA_OPTIMIZATION_SKIPPED: {summary_val}"
        );
        assert!(
            summary_val["drill_down"].get("dna").is_none(),
            "Executive summary must omit drill_down['dna'] when all chains skipped DNA optimization"
        );
    }

    fn make_synthetic_batch_report(count: usize) -> ConstructAuditReportDto {
        use pvault_core::epistasis::{
            BatchLeaderboardMeta, BatchRankingMode, ConstructBatchRankEntry, FitnessSource,
        };

        let mut rep = make_synthetic_report(1, 0);
        rep.batch_leaderboard_meta = Some(BatchLeaderboardMeta {
            ranking_mode: BatchRankingMode::ParentAnchored,
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            neff: Some(42.0),
            mpnn_model: Some("ProteinMPNN".to_owned()),
            multi_mutant_mode: None,
        });
        rep.batch_leaderboard = Some(
            (0..count)
                .map(|idx| ConstructBatchRankEntry {
                    rank: u16::try_from(idx + 1).expect("rank"),
                    construct_idx: u16::try_from(idx).expect("idx"),
                    construct_label: format!("V{idx:02}_S100R"),
                    status: BatchVariantStatus::Scored,
                    mutated_sites: 1,
                    composite_score: Some(1.25 - (idx as f32) * 0.05),
                    msa_delta_e: Some(0.8),
                    epistatic_penalty: Some(-0.1),
                    mpnn_3d_delta_e: Some(0.55),
                    ultraconserved_violations: 1,
                    effect_class: Some(MutationalEffectClass::Beneficial),
                    unscored_positions: Vec::new(),
                    top_defect: None,
                    site: Some("100:buried".to_owned()),
                    delta_mass_da: Some(69.0691),
                    breaks_3d_disulfide: false,
                    mpnn_3d_status: None,
                    unmodeled_3d_sites: Vec::new(),
                })
                .collect(),
        );
        rep
    }

    #[test]
    fn batch_leaderboard_canonical_keys_identical_across_inline_spilled_and_resource() {
        let rep = make_synthetic_batch_report(40);
        let mut small_rep = rep.clone();
        small_rep
            .batch_leaderboard
            .as_mut()
            .expect("lb")
            .truncate(2);
        let mk_inline = |report| McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            report,
        };
        let (inline_val, _) =
            serialize_normalized_audit_json(&mk_inline(small_rep)).expect("inline json");
        let (_, full_raw) =
            serialize_normalized_audit_json(&mk_inline(rep.clone())).expect("full json");

        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            Some(10),
            Arc::from(full_raw.as_str()),
        )
        .expect("handle");
        let summary_val = build_executive_summary_under_budget(
            &rep,
            Some(10),
            AuditSummaryReason::PayloadExceededBudget,
            AuditSpillPointers {
                report_handle: Some(handle),
                report_path: None,
                download_url: None,
                report_bytes: full_raw.len(),
            },
            &json!(11),
        )
        .expect("summary");
        let wrapped = wrap_lossless_tool_call_response(
            json!(11),
            summary_val.clone(),
            MAX_MCP_AUDIT_SUMMARY_BYTES,
        )
        .expect("wrap")
        .expect("summary fits <= 6,144 B");
        assert!(wrapped.len() <= MAX_MCP_AUDIT_SUMMARY_BYTES);

        let res_resp = crate::resources::read_audit_resource_payload(
            &mut store,
            &format!("pvault://audit/@{handle}/leaderboard?offset=0&limit=4"),
        )
        .expect("read leaderboard");
        let res_val: Value =
            serde_json::from_str(res_resp["contents"][0]["text"].as_str().expect("text"))
                .expect("parse leaderboard");

        for (surface, row) in [
            ("inline", &inline_val["batch_leaderboard"][0]),
            ("spilled_summary", &summary_val["batch_leaderboard"][0]),
            ("resource_leaderboard", &res_val["batch_leaderboard"][0]),
        ] {
            assert_eq!(row["construct_label"], json!("V00_S100R"), "{surface}");
            assert!(row["composite_score"].as_f64().is_some(), "{surface}");
            assert_eq!(row["effect_class"], json!("beneficial"), "{surface}");
            assert_eq!(row["ultraconserved_violations"], json!(1), "{surface}");
            for forbidden in ["label", "score", "effect", "violations"] {
                assert!(
                    row.get(forbidden).is_none(),
                    "{surface} must never emit legacy renamed key '{forbidden}': {row}"
                );
            }
        }
    }

    #[test]
    fn mcp_projection_suppresses_unrequested_pross_rescue_skipped_with_count_coherence() {
        let mut rep = make_synthetic_report(1, 0);
        rep.checks.skipped = vec![
            SkippedCheckDto {
                chain_id: Some(1),
                code: AuditSkippedCode::ProssRescueSkipped,
                reason: "Mutagenic 3D PROSS/SERp rescue variants not requested.".to_owned(),
            },
            SkippedCheckDto {
                chain_id: None,
                code: AuditSkippedCode::ProssRescueSkipped,
                reason:
                    "All 2 unique chains: mutagenic 3D PROSS/SERp rescue variants not requested."
                        .to_owned(),
            },
            SkippedCheckDto {
                chain_id: Some(1),
                code: AuditSkippedCode::Surface3dSkipped,
                reason: "No linked .p3d 3D structure resolved.".to_owned(),
            },
        ];
        rep.skipped_count = rep.checks.skipped.len();

        let mut trimmed = rep.clone();
        let _ = apply_default_mcp_inline_trim(&mut trimmed, McpAuditInlineTrimConfig::default());
        assert_eq!(trimmed.checks.skipped.len(), 1);
        assert_eq!(trimmed.skipped_count, 1);
        assert_eq!(
            trimmed.checks.skipped[0].code,
            AuditSkippedCode::Surface3dSkipped
        );

        let handle = AuditReportHandleId::new(12).expect("handle");
        let summary = build_executive_summary_under_budget(
            &rep,
            None,
            AuditSummaryReason::RequestedSummary,
            AuditSpillPointers {
                report_handle: Some(handle),
                report_path: None,
                download_url: None,
                report_bytes: 9_000,
            },
            &json!(12),
        )
        .expect("summary");
        assert_eq!(summary["summary_counts"]["skipped_count"], json!(1));
        assert!(
            !serde_json::to_string(&summary)
                .expect("ser")
                .contains("PROSS_RESCUE_SKIPPED")
        );
    }

    fn make_synthetic_dms_report(n_singles: usize, n_doubles: usize) -> ConstructAuditReportDto {
        use pvault_core::epistasis::{
            DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget, FitnessSource,
        };
        use pvault_core::types::{CentroidCol1, ConstructSpan1};

        let mut rep = make_synthetic_report(1, 0);
        let singles: Vec<DmsSingleMutantEntry> = (0..n_singles)
            .map(|i| {
                let p = u16::try_from((i % 20) + 1).expect("pos");
                DmsSingleMutantEntry {
                    rank: u16::try_from(i + 1).expect("rank"),
                    centroid_col: CentroidCol1::new(p),
                    construct_pos: ConstructPos1::new(p),
                    wt_aa: 'A',
                    mut_aa: 'V',
                    mutation_code: format!("A{p}V"),
                    composite_score: 2.0 - (i as f32) * 0.02,
                    msa_delta_e: Some(1.1),
                    epistatic_penalty: Some(0.2),
                    mpnn_3d_delta_e: Some(0.7),
                    ultraconserved: false,
                    redox_cys_warning: false,
                }
            })
            .collect();
        let doubles: Vec<DmsDoubleMutantEntry> = (0..n_doubles)
            .map(|i| {
                let p = u16::try_from((i % 18) + 1).expect("pos");
                DmsDoubleMutantEntry {
                    rank: u16::try_from(i + 1).expect("rank"),
                    centroid_col_i: CentroidCol1::new(p).expect("ci"),
                    construct_pos_i: ConstructPos1::new(p),
                    wt_i: 'A',
                    mut_i: 'V',
                    centroid_col_j: CentroidCol1::new(p + 1).expect("cj"),
                    construct_pos_j: ConstructPos1::new(p + 1),
                    wt_j: 'L',
                    mut_j: 'I',
                    mutation_code: format!("A{p}V+L{}I", p + 1),
                    composite_score: 2.8 - (i as f32) * 0.03,
                    delta_log_odds: 1.5,
                    epistatic_synergy: 1.3 - (i as f32) * 0.03,
                    mutual_info_apc_bits: 0.35,
                    redox_cys_warning: false,
                }
            })
            .collect();
        rep.dms_window = Some(WindowedDmsReport {
            target: DmsWindowTarget::Construct {
                span: ConstructSpan1::from_raw_1based(1, 20).expect("span"),
            },
            centroid_span: None,
            window_cols: 20,
            evaluated_single_mutants: 380,
            evaluated_double_mutants: 200,
            mutable_columns_count: 20,
            locked_columns_count: 0,
            locked_positions: Vec::new(),
            unaligned_positions: Vec::new(),
            top_single_mutants: singles,
            top_double_mutants: doubles,
            fitness_source: Some(FitnessSource::MsaPlusMpnn3d),
            oxidizing_redox_cys_note: None,
        });
        rep
    }

    #[test]
    fn spilled_dms_summary_populates_dms_drilldown_and_reads_lossless_under_16k() {
        let rep = make_synthetic_dms_report(36, 18);
        let full_resp = McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            report: rep.clone(),
        };
        let (_, full_raw) = serialize_normalized_audit_json(&full_resp).expect("full raw");
        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            Some(10),
            Arc::from(full_raw.as_str()),
        )
        .expect("handle");

        let summary_val = build_executive_summary_under_budget(
            &rep,
            Some(10),
            AuditSummaryReason::PayloadExceededBudget,
            AuditSpillPointers {
                report_handle: Some(handle),
                report_path: None,
                download_url: None,
                report_bytes: full_raw.len(),
            },
            &json!(13),
        )
        .expect("summary");
        assert!(
            summary_val["omitted_dms_count"].as_u64().unwrap_or(0) > 0,
            "large DMS report must trim entries in executive summary: {summary_val}"
        );
        let expected_dms_uri = format!("pvault://audit/@{handle}/dms");
        assert_eq!(summary_val["drill_down"]["dms"], json!(expected_dms_uri));

        let dms_res = crate::resources::read_audit_resource_payload(&mut store, &expected_dms_uri)
            .expect("read dms drill-down");
        let dms_raw = serde_json::to_string(&dms_res).expect("ser");
        assert!(dms_raw.len() < crate::MAX_MCP_RESPONSE_BYTES);
        let dms_body: Value =
            serde_json::from_str(dms_res["contents"][0]["text"].as_str().expect("text"))
                .expect("parse dms");
        assert_eq!(
            dms_body["dms_window"]["top_single_mutants"]
                .as_array()
                .map(Vec::len),
            Some(36)
        );
        assert_eq!(
            dms_body["dms_window"]["top_double_mutants"]
                .as_array()
                .map(Vec::len),
            Some(18)
        );
        assert_eq!(dms_body["has_more"], json!(false));
    }
}
