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
    AuditCheckModality, AuditChecksLedgerDto, AuditConflictCode, AuditObservationCode, AuditScope,
    AuditSkippedCode, ConstructAuditReportDto, ConstructNoveltyStatus, EvidenceCoverageDto,
    MembraneAssociationKindDto, SubcellularCompartmentDto, SubcellularLocalizationDto,
    TemplateCaveatKind,
};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::dna::DnaEditReason;
use pvault_core::epistasis::{
    BatchLeaderboardMeta, BatchVariantStatus, ConstructFitnessSummary, MutationalEffectClass,
    WindowedDmsReport,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_SUMMARY_HEADER_CHARS: usize = 64;
const MAX_SUMMARY_LEADERBOARD_LABEL_CHARS: usize = 48;
const MAX_SUMMARY_INLINE_LEADERBOARD_ROWS: usize = 16;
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

/// Exact finding, partial/not-evaluated, and skipped count rollup emitted on [`McpAuditExecutiveSummaryResponse`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AuditSummaryCountsDto {
    #[serde(rename = "detected_conflicts")]
    pub(crate) conflicts: usize,
    pub(crate) partial_checks: usize,
    pub(crate) not_evaluated_checks: usize,
    #[serde(rename = "observation_count")]
    pub(crate) observations: usize,
    #[serde(rename = "skipped_count")]
    pub(crate) skipped: usize,
}

/// Compact decomposed `PVVEP08` factual fitness rollup surfaced inside
/// [`AuditChainSummaryDto`] (`RM-181`, `INV-5.1`, `INV-W2-FITNESS-AUDIT-ONLY-3`; zero new MCP
/// `tools/list` parameters).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct CompactChainFitnessSummaryDto {
    /// Additive (independent) fused `ΔE` in calibrated log-odds bits.
    pub(crate) additive_delta_e: f32,
    /// Pairwise `J_ij` + Hopfield epistatic `ΔE` in calibrated log-odds bits.
    pub(crate) epistatic_delta_e: f32,
    /// 3D-contact-local `Struct3dTowerV4` epistatic `ΔE` in calibrated bits (`None` for `< 2` mutations).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) delta_e_epi_struct3d: Option<f32>,
    /// Global Hopfield + sequence-graph `EvoTowerV6` epistatic `ΔE` in calibrated bits (`None` for `< 2` mutations).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) delta_e_epi_evo: Option<f32>,
    /// Total fused `ΔE` (`additive + epistatic`) in calibrated log-odds bits.
    pub(crate) total_delta_e: f32,
    /// Decomposed `Struct3dTower` 3D structural pillar $\Delta E$ in calibrated log-odds bits (`log2`; `None` if 3D absent).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) struct3d_delta_e: Option<f32>,
    /// Decomposed `EvoTower` MSA evolutionary pillar $\Delta E$ in calibrated log-odds bits (`log2`; `None` if Evo absent).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) evo_delta_e: Option<f32>,
}

impl CompactChainFitnessSummaryDto {
    fn from_summary(s: &ConstructFitnessSummary) -> Self {
        Self {
            additive_delta_e: s.delta_e_indep,
            epistatic_delta_e: s.delta_e_epistatic,
            delta_e_epi_struct3d: s.delta_e_epi_struct3d,
            delta_e_epi_evo: s.delta_e_epi_evo,
            total_delta_e: s.delta_e_total,
            struct3d_delta_e: s.struct3d_delta_e,
            evo_delta_e: s.evo_delta_e,
        }
    }
}

/// Compact compartment probability pair emitted on [`CompactSubcellularLocalizationDto`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize)]
pub(crate) struct CompactCompartmentProbDto {
    pub(crate) compartment: SubcellularCompartmentDto,
    pub(crate) probability: f32,
}

/// Compact `<= ~120 B` per-chain `PVTOPO05` subcellular localization summary surfaced inside
/// [`AuditChainSummaryDto`] (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`, `INV-MCP-AUDIT-8K-COMPACT-3`).
/// Full 10-compartment + 4-membrane-association probability vectors and all qualifying motif
/// spans page losslessly via `pvault://audit/@<handle>/chain/{id}`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct CompactSubcellularLocalizationDto {
    pub(crate) top_compartments: Vec<CompactCompartmentProbDto>,
    pub(crate) membrane_association: MembraneAssociationKindDto,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) motif_span: Option<ConstructSpan1>,
}

impl CompactSubcellularLocalizationDto {
    fn from_full(loc: &SubcellularLocalizationDto) -> Self {
        let top_compartments: Vec<CompactCompartmentProbDto> = loc
            .top_compartments
            .iter()
            .take(SubcellularLocalizationDto::MAX_COMPACT_TOP_COMPARTMENTS)
            .map(|c| CompactCompartmentProbDto {
                compartment: c.compartment,
                probability: (c.probability * 1000.0).round() / 1000.0,
            })
            .collect();
        let motif_span = loc.top_compartments.first().and_then(|c| c.motif_span);
        Self {
            top_compartments,
            membrane_association: loc.primary_membrane_association,
            motif_span,
        }
    }
}

/// Compact 1-line per-chain overview emitted on [`McpAuditExecutiveSummaryResponse`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct AuditChainSummaryDto {
    pub(crate) chain_id: u32,
    pub(crate) header: String,
    pub(crate) seq_len: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mature_len: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mature_mw_da: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) signal_peptide_cleavage_pos: Option<ConstructPos1>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) cofactors: Vec<String>,
    pub(crate) evidence_coverage: EvidenceCoverageDto,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) identical_to_chain_id: Option<u32>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) detected_conflicts: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) observation_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) primary_template: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_conflict_codes: Vec<AuditConflictCode>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_observation_codes: Vec<AuditObservationCode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) vep_fitness: Option<CompactChainFitnessSummaryDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) subcellular_localization: Option<CompactSubcellularLocalizationDto>,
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) drill_down: BTreeMap<String, String>,
    #[serde(flatten)]
    pub(crate) report: ConstructAuditReportDto,
}

impl McpAuditInlineResponse {
    /// Synchronizes `report_handle` and populated-only `drill_down` URIs in lockstep so every
    /// inline response exposing `report_handle` also exposes `drill_down` (`INV-LANE-A-6`).
    pub(crate) fn set_report_handle_with_drilldown(
        &mut self,
        handle: Option<AuditReportHandleId>,
        canonical_report: &ConstructAuditReportDto,
    ) {
        self.report_handle = handle;
        self.drill_down = handle.map_or_default(|h| build_audit_drilldown_map(h, canonical_report));
    }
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rank: Option<u32>,
    pub(crate) construct_label: String,
    #[serde(skip_serializing_if = "is_scored_status")]
    pub(crate) status: BatchVariantStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) composite_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) evo_delta_e: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) delta_e_epistatic: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) delta_e_epi_struct3d: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) delta_e_epi_evo: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) struct3d_delta_e: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effect_class: Option<MutationalEffectClass>,
    #[serde(skip_serializing_if = "is_zero_u16")]
    pub(crate) ultraconserved_violations: u16,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) unscored_positions: Vec<ConstructPos1>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) primary_edit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) site: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub(crate) breaks_3d_disulfide: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) struct3d_status: Option<pvault_core::epistasis::BatchStruct3dStatus>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) unmodeled_3d_sites: Vec<ConstructPos1>,
}

/// Closed 1-byte provenance describing how an overflowed `batch_leaderboard` was truncated on
/// [`McpAuditExecutiveSummaryResponse`] (`size_of == 1`, `Option == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LeaderboardTruncationMode {
    /// Both top-ranked (head) and worst-ranked/most pathogenic (tail) rows retained (`len >= 2`, middle elided).
    HeadAndTail = 1,
    /// Tight byte-budget trimming left only the top-1 head row (`len == 1`, zero tail rows).
    HeadOnly = 2,
}

const _: () = assert!(core::mem::size_of::<LeaderboardTruncationMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LeaderboardTruncationMode>>() == 1);

impl LeaderboardTruncationMode {
    #[inline]
    #[must_use]
    pub(crate) const fn resolve(retained_len: usize, omitted_count: usize) -> Option<Self> {
        if omitted_count == 0 || retained_len == 0 {
            None
        } else if retained_len >= 2 {
            Some(Self::HeadAndTail)
        } else {
            Some(Self::HeadOnly)
        }
    }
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
    pub(crate) audit_scope: AuditScope,
    pub(crate) audit_checks: AuditChecksLedgerDto,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) unchecked_modalities: Vec<AuditCheckModality>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) template_caveats: Vec<TemplateCaveatKind>,
    pub(crate) evidence_coverage: EvidenceCoverageDto,
    pub(crate) intent: ConstructCompartmentIntent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) host: Option<pvault_core::biophysics::ExpressionHost>,
    pub(crate) novelty_status: ConstructNoveltyStatus,
    pub(crate) chain_count: usize,
    pub(crate) summary_counts: AuditSummaryCountsDto,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_conflict_codes: Vec<AuditConflictCode>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_observation_codes: Vec<AuditObservationCode>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) top_skipped_codes: Vec<AuditSkippedCode>,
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
    pub(crate) leaderboard_truncation_mode: Option<LeaderboardTruncationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dms_window: Option<WindowedDmsReport>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) omitted_dms_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mass_spec_summary: Option<McpMassSpecExecutiveSummaryDto>,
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

/// Compact per-chain LC-MS & proteolytic digest rollup retained inside
/// [`McpAuditExecutiveSummaryResponse`] when `report.mass_spec.is_some()` (`INV-MS-MCP-BUDGET-4`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct McpMassSpecChainSummaryDto {
    pub(crate) chain_id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_proteoform_match: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_delta_da: Option<f64>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) proteoform_match_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) digest_protease: Option<pvault_core::biophysics::DigestProteaseKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) observable_coverage_pct: Option<f32>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) blind_spot_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_recommended_protease: Option<pvault_core::biophysics::DigestProteaseKind>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(crate) isobaric_variant_count: usize,
}

/// Executive Summary mass-spec rollup (`0 B` when `report.mass_spec.is_none()`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct McpMassSpecExecutiveSummaryDto {
    pub(crate) chains: Vec<McpMassSpecChainSummaryDto>,
}

fn build_mass_spec_executive_summary(
    report: &ConstructAuditReportDto,
) -> Option<McpMassSpecExecutiveSummaryDto> {
    let ms = report.mass_spec.as_ref()?;
    let mut chains = Vec::with_capacity(ms.chains.len());
    for ch in &ms.chains {
        let Some(ref analysis) = ch.analysis else {
            continue;
        };
        let top_match = analysis.proteoform_matches.first();
        let dig = analysis.digest.as_ref();
        let isobaric_variant_count = dig.map_or(0, |d| {
            d.variant_diffs
                .iter()
                .filter(|v| {
                    v.resolution_class
                        != pvault_core::biophysics::VariantMsResolutionClass::Resolvable
                })
                .count()
        });
        chains.push(McpMassSpecChainSummaryDto {
            chain_id: ch.chain_id,
            top_proteoform_match: top_match.map(|m| m.variant_code.clone()),
            top_delta_da: top_match.map(|m| m.delta_da),
            proteoform_match_count: analysis.proteoform_matches.len(),
            digest_protease: dig.map(|d| d.protease),
            observable_coverage_pct: dig.map(|d| d.observable_coverage_pct),
            blind_spot_count: dig.map_or(0, |d| d.blind_spot_spans.len()),
            top_recommended_protease: dig
                .and_then(|d| d.recommended_proteases.first())
                .map(|r| r.protease),
            isobaric_variant_count,
        });
    }
    if chains.is_empty() {
        None
    } else {
        Some(McpMassSpecExecutiveSummaryDto { chains })
    }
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

/// Applies the default MCP inline wire trim to a cloned [`ConstructAuditReportDto`]:
/// 1. Omits titration curves and unrequested `chains[].epistasis` unless
///    `cfg.explicit_include_epistasis == true`.
/// 2. On batch/DMS calls (`cfg.compact_batch_or_dms_parent`), compacts bulky parent chain
///    sub-objects (`surface_audit`, `buffer_audit`, `cleavage_profile`, `domains`, `cofactors`,
///    `unmodeled_3d_spans`, `nglyc_sequon_spans`, etc.) while keeping core parent summary scalars
///    and `primary_template`.
///
/// Returns `true` iff step 2 actually stripped at least one non-empty parent detail section.
pub(crate) fn apply_default_mcp_inline_trim(
    report: &mut ConstructAuditReportDto,
    cfg: McpAuditInlineTrimConfig,
) -> bool {
    for ch in &mut report.chains {
        if let Some(ref mut buf) = ch.buffer_audit {
            buf.strip_titration_curves();
        }
        if !cfg.explicit_include_epistasis {
            ch.epistasis = None;
            let is_analytical_msa = ch.construct_fitness.as_ref().is_some_and(|f| {
                f.fitness_source
                    == Some(pvault_core::epistasis::FitnessSource::AnalyticalMsaFallback)
            });
            if !is_analytical_msa {
                ch.epistasis_gating_mode = None;
                ch.epistasis_contact_source = None;
                ch.epistasis_contact_template = None;
            }
        }
    }
    if let Some(ref mut buf) = report.complex_buffer_audit {
        buf.strip_titration_curves();
    }
    for comp in &mut report.covalent_complex_components {
        comp.buffer_audit.strip_titration_curves();
    }
    if !cfg.compact_batch_or_dms_parent {
        return false;
    }
    let mut stripped_parent = false;
    stripped_parent |= report.complex_buffer_audit.take().is_some();
    if !report.covalent_complex_components.is_empty() {
        report.covalent_complex_components.clear();
        stripped_parent = true;
    }
    for ch in &mut report.chains {
        if let Some(surf) = ch.surface_audit.take() {
            if ch.primary_template.is_none() {
                ch.primary_template = surf.template_accession;
            }
            stripped_parent = true;
        }
        stripped_parent |= ch.buffer_audit.take().is_some()
            | ch.cleavage_profile.take().is_some()
            | ch.exact_mass.take().is_some()
            | ch.subcellular_localization.take().is_some();
        stripped_parent |= !ch.domains.is_empty()
            | !ch.unmodeled_3d_spans.is_empty()
            | !ch.nglyc_sequon_spans.is_empty()
            | !ch.liability_motifs.is_empty()
            | !ch.compartment_hints.is_empty()
            | !ch.cofactors.is_empty();
        ch.domains.clear();
        ch.unmodeled_3d_spans.clear();
        ch.nglyc_sequon_spans.clear();
        ch.liability_motifs.clear();
        ch.compartment_hints.clear();
        ch.cofactors.clear();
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
    if !report.conflicts.is_empty() || !report.observations.is_empty() || !report.skipped.is_empty()
    {
        map.insert(
            "findings".to_owned(),
            format!("pvault://audit/@{handle}/findings?offset=0"),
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

fn collect_top_conflict_codes(
    report: &ConstructAuditReportDto,
    chain_id: Option<u32>,
    limit: usize,
) -> Vec<AuditConflictCode> {
    let mut codes = Vec::new();
    for finding in &report.conflicts {
        if let Some(cid) = chain_id
            && !finding.affects_chain(cid)
        {
            continue;
        }
        if !codes.contains(&finding.code) {
            codes.push(finding.code);
            if codes.len() >= limit {
                return codes;
            }
        }
    }
    codes
}

fn collect_top_observation_codes(
    report: &ConstructAuditReportDto,
    chain_id: Option<u32>,
    limit: usize,
) -> Vec<AuditObservationCode> {
    let mut codes = Vec::new();
    for finding in &report.observations {
        if let Some(cid) = chain_id
            && !finding.affects_chain(cid)
        {
            continue;
        }
        if !codes.contains(&finding.code) {
            codes.push(finding.code);
            if codes.len() >= limit {
                return codes;
            }
        }
    }
    codes
}

fn collect_top_skipped_codes(
    report: &ConstructAuditReportDto,
    limit: usize,
) -> Vec<AuditSkippedCode> {
    let mut codes = Vec::new();
    for finding in &report.skipped {
        if !codes.contains(&finding.code) {
            codes.push(finding.code);
            if codes.len() >= limit {
                return codes;
            }
        }
    }
    codes
}

struct ChainSummaryMatureFields {
    mature_len: Option<u16>,
    mature_mw_da: Option<f32>,
    cofactors: Vec<String>,
}

fn extract_chain_summary_mature_and_cofactors(
    resolved: &pvault_audit::ChainViabilityDto,
) -> ChainSummaryMatureFields {
    let clean_untagged_no_sp = resolved.cleavage_profile.is_none()
        && !resolved.has_signal_peptide
        && resolved.signal_peptide_cleavage_pos.is_none()
        && resolved
            .exact_mass
            .as_ref()
            .is_some_and(|em| em.mature_reduced.is_none());
    let mature_len = resolved
        .cleavage_profile
        .as_ref()
        .map(|c| c.mature_len)
        .filter(|&n| n > 0)
        .or_else(|| {
            clean_untagged_no_sp
                .then(|| u16::try_from(resolved.seq_len).ok())
                .flatten()
        });
    let mature_mw_da = resolved
        .cleavage_profile
        .as_ref()
        .and_then(|c| c.mature_mw_da)
        .or_else(|| {
            clean_untagged_no_sp
                .then(|| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "Protein MW in Da is bounded (<10 MDa) and matches CleavageMatureProfileDto::mature_mw_da (f32)"
                    )]
                    resolved
                        .exact_mass
                        .as_ref()
                        .map(|em| em.expressed.average_da as f32)
                })
                .flatten()
        });
    let mut cofactors = Vec::new();
    for cof in &resolved.cofactors {
        if !cof.label.is_empty() && !cofactors.iter().any(|l| l == &cof.label) {
            cofactors.push(cof.label.clone());
            if cofactors.len() >= 8 {
                break;
            }
        }
    }
    ChainSummaryMatureFields {
        mature_len,
        mature_mw_da,
        cofactors,
    }
}

fn build_chain_summaries(report: &ConstructAuditReportDto) -> Vec<AuditChainSummaryDto> {
    report
        .chains
        .iter()
        .map(|ch| {
            let resolved = report.resolve_chain(ch.chain_id).unwrap_or(ch);
            let detected_conflicts = report
                .conflicts
                .iter()
                .filter(|c| c.affects_chain(ch.chain_id))
                .count();
            let observation_count = report
                .observations
                .iter()
                .filter(|o| o.affects_chain(ch.chain_id))
                .count();
            let primary_template = resolved.primary_template.clone().or_else(|| {
                resolved
                    .surface_audit
                    .as_ref()
                    .and_then(|s| s.template_accession.clone())
            });
            let vep_fitness = resolved
                .construct_fitness
                .as_ref()
                .map(CompactChainFitnessSummaryDto::from_summary);
            let subcellular_localization = ch
                .identical_to_chain_id
                .is_none()
                .then(|| {
                    resolved
                        .subcellular_localization
                        .as_ref()
                        .map(CompactSubcellularLocalizationDto::from_full)
                })
                .flatten();
            let mature = extract_chain_summary_mature_and_cofactors(resolved);
            AuditChainSummaryDto {
                chain_id: ch.chain_id,
                header: truncate_header_utf8(&ch.header, MAX_SUMMARY_HEADER_CHARS),
                seq_len: ch.seq_len,
                mature_len: mature.mature_len,
                mature_mw_da: mature.mature_mw_da,
                signal_peptide_cleavage_pos: resolved.signal_peptide_cleavage_pos,
                cofactors: mature.cofactors,
                evidence_coverage: ch.evidence_coverage,
                identical_to_chain_id: ch.identical_to_chain_id,
                detected_conflicts,
                observation_count,
                primary_template,
                top_conflict_codes: collect_top_conflict_codes(
                    report,
                    Some(ch.chain_id),
                    MAX_CHAIN_TOP_ISSUE_CODES,
                ),
                top_observation_codes: collect_top_observation_codes(
                    report,
                    Some(ch.chain_id),
                    MAX_CHAIN_TOP_ISSUE_CODES,
                ),
                vep_fitness,
                subcellular_localization,
            }
        })
        .collect()
}

fn project_compact_leaderboard_row(
    entry: &pvault_core::epistasis::ConstructBatchRankEntry,
) -> CompactBatchRankRowDto {
    CompactBatchRankRowDto {
        rank: entry.rank,
        construct_label: truncate_header_utf8(
            &entry.construct_label,
            MAX_SUMMARY_LEADERBOARD_LABEL_CHARS,
        ),
        status: entry.status,
        composite_score: entry.composite_score,
        evo_delta_e: entry.evo_delta_e,
        delta_e_epistatic: entry.delta_e_epistatic,
        delta_e_epi_struct3d: entry.delta_e_epi_struct3d,
        delta_e_epi_evo: entry.delta_e_epi_evo,
        struct3d_delta_e: entry.struct3d_delta_e,
        effect_class: entry.effect_class,
        ultraconserved_violations: entry.ultraconserved_violations,
        unscored_positions: entry.unscored_positions.clone(),
        primary_edit: entry.primary_edit.clone(),
        site: entry.site.clone(),
        breaks_3d_disulfide: entry.breaks_3d_disulfide,
        struct3d_status: entry.struct3d_status,
        unmodeled_3d_sites: entry.unmodeled_3d_sites.clone(),
    }
}

fn build_compact_leaderboard_rows(
    report: &ConstructAuditReportDto,
) -> (
    Vec<CompactBatchRankRowDto>,
    usize,
    Option<LeaderboardTruncationMode>,
) {
    let Some(entries) = report.batch_leaderboard.as_deref() else {
        return (Vec::new(), 0, None);
    };
    if entries.len() <= MAX_SUMMARY_INLINE_LEADERBOARD_ROWS {
        let rows = entries
            .iter()
            .map(project_compact_leaderboard_row)
            .collect();
        return (rows, 0, None);
    }
    let head = MAX_SUMMARY_INLINE_LEADERBOARD_ROWS / 2;
    let tail = MAX_SUMMARY_INLINE_LEADERBOARD_ROWS - head;
    let omitted = entries
        .len()
        .saturating_sub(MAX_SUMMARY_INLINE_LEADERBOARD_ROWS);
    let mut rows = Vec::with_capacity(MAX_SUMMARY_INLINE_LEADERBOARD_ROWS);
    rows.extend(entries[..head].iter().map(project_compact_leaderboard_row));
    rows.extend(
        entries[entries.len() - tail..]
            .iter()
            .map(project_compact_leaderboard_row),
    );
    let mode = LeaderboardTruncationMode::resolve(rows.len(), omitted);
    (rows, omitted, mode)
}

fn trim_one_executive_summary_entry(summary: &mut McpAuditExecutiveSummaryResponse) -> bool {
    for ch in summary.chains.iter_mut().rev() {
        if ch.subcellular_localization.take().is_some() {
            return true;
        }
    }
    for ch in summary.chains.iter_mut().rev() {
        if ch.vep_fitness.take().is_some() {
            return true;
        }
    }
    for ch in summary.chains.iter_mut().rev() {
        if ch.cofactors.pop().is_some() {
            return true;
        }
    }
    for ch in summary.chains.iter_mut().rev() {
        if ch.mature_mw_da.take().is_some() {
            return true;
        }
    }
    for ch in summary.chains.iter_mut().rev() {
        if ch.mature_len.take().is_some() {
            return true;
        }
    }
    for ch in summary.chains.iter_mut().rev() {
        if ch.signal_peptide_cleavage_pos.take().is_some() {
            return true;
        }
    }
    if let Some(ref mut ms_sum) = summary.mass_spec_summary {
        if ms_sum.chains.len() > 1 {
            ms_sum.chains.pop();
            return true;
        }
        summary.mass_spec_summary = None;
        return true;
    }
    if let Some(ref mut dms) = summary.dms_window {
        if dms.most_deleterious_sites.pop().is_some() {
            return true;
        }
        if dms.top_single_mutants.pop().is_some() {
            summary.omitted_dms_count = summary.omitted_dms_count.saturating_add(1);
            return true;
        }
        summary.dms_window = None;
        return true;
    }
    if !summary.batch_leaderboard.is_empty() {
        let len = summary.batch_leaderboard.len();
        if len > 2 {
            // Preserve both best (head) and worst/most pathogenic (tail) extremes.
            summary.batch_leaderboard.remove(len / 2);
        } else {
            summary.batch_leaderboard.pop();
        }
        summary.omitted_leaderboard_count = summary.omitted_leaderboard_count.saturating_add(1);
        summary.leaderboard_truncation_mode = LeaderboardTruncationMode::resolve(
            summary.batch_leaderboard.len(),
            summary.omitted_leaderboard_count,
        );
        return true;
    }
    if summary.chains.pop().is_some() {
        summary.omitted_chains_count = summary.omitted_chains_count.saturating_add(1);
        return true;
    }
    if summary.top_observation_codes.pop().is_some() {
        return true;
    }
    if summary.top_skipped_codes.pop().is_some() {
        return true;
    }
    summary.top_conflict_codes.pop().is_some()
}

/// Constructs an [`McpAuditExecutiveSummaryResponse`] guaranteed to serialize strictly
/// `<= MAX_MCP_AUDIT_SUMMARY_BYTES` (`<= 6,144 B`) inside its JSON-RPC tool envelope, preserving
/// top `batch_leaderboard` / `dms_window` rows, top findings, and populated-only `drill_down` URIs.
pub(crate) fn build_executive_summary_under_budget(
    report: &ConstructAuditReportDto,
    cluster_id: Option<u32>,
    summary_reason: AuditSummaryReason,
    spill: AuditSpillPointers,
    req_id: &Value,
) -> anyhow::Result<Value> {
    let (batch_leaderboard, omitted_leaderboard_count, leaderboard_truncation_mode) =
        build_compact_leaderboard_rows(report);
    let drill_down = spill
        .report_handle
        .map_or_else(BTreeMap::new, |h| build_audit_drilldown_map(h, report));
    let mut summary = McpAuditExecutiveSummaryResponse {
        vault: report.vault.clone(),
        cluster_id,
        summary_reason,
        audit_scope: report.audit_scope,
        audit_checks: report.audit_checks,
        unchecked_modalities: report.audit_checks.unchecked_modalities(),
        template_caveats: report.template_caveats.clone(),
        evidence_coverage: report.evidence_coverage,
        intent: report.intent,
        host: report.host,
        novelty_status: report.novelty_status,
        chain_count: report.chains.len(),
        summary_counts: AuditSummaryCountsDto {
            conflicts: report.detected_conflicts,
            partial_checks: report.partial_checks,
            not_evaluated_checks: report.not_evaluated_checks,
            observations: report.observation_count,
            skipped: report.skipped_count,
        },
        top_conflict_codes: collect_top_conflict_codes(report, None, MAX_REPORT_TOP_ISSUE_CODES),
        top_observation_codes: collect_top_observation_codes(
            report,
            None,
            MAX_REPORT_TOP_ISSUE_CODES,
        ),
        top_skipped_codes: collect_top_skipped_codes(report, MAX_REPORT_TOP_ISSUE_CODES),
        chains: build_chain_summaries(report),
        omitted_chains_count: 0,
        batch_leaderboard_meta: report.batch_leaderboard_meta.clone(),
        batch_leaderboard,
        omitted_leaderboard_count,
        leaderboard_truncation_mode,
        dms_window: report.dms_window.clone(),
        omitted_dms_count: 0,
        mass_spec_summary: build_mass_spec_executive_summary(report),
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

/// Returns `true` iff any conflict or observation carries glass-box `evidence_terms`.
#[must_use]
pub(crate) fn report_has_evidence_terms(report: &ConstructAuditReportDto) -> bool {
    report
        .conflicts
        .iter()
        .any(|c| !c.evidence_terms.is_empty())
        || report
            .observations
            .iter()
            .any(|o| !o.evidence_terms.is_empty())
}

/// Stage-1 MCP compaction (`INV-5.1` / `RM-128` Phase 2B): strips `evidence_terms` FIRST across
/// conflicts and observations while preserving every finding and calibrated
/// `posterior_probability` intact inline.
/// Returns the total number of evidence terms removed (`0` if none were present).
pub(crate) fn strip_evidence_terms_for_inline_budget(
    report: &mut ConstructAuditReportDto,
) -> usize {
    let mut removed = 0usize;
    for conflict in &mut report.conflicts {
        removed = removed.saturating_add(conflict.evidence_terms.len());
        conflict.evidence_terms.clear();
    }
    for obs in &mut report.observations {
        removed = removed.saturating_add(obs.evidence_terms.len());
        obs.evidence_terms.clear();
    }
    removed
}

/// Stage-2l MCP compaction (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`, `INV-5.1`): compacts full
/// 10-compartment + 4-membrane-association probability vectors on Buffer 2 down to top-2
/// compartments + primary membrane association while preserving lossless full vectors in Buffer 1
/// (`pvault://audit/@<handle>/chain/{id}`).
pub(crate) fn compact_subcellular_localization_for_inline_budget(
    report: &mut ConstructAuditReportDto,
) -> usize {
    let mut compacted = 0usize;
    for chain in &mut report.chains {
        if let Some(ref mut loc) = chain.subcellular_localization
            && loc.compact_to_summary()
        {
            compacted = compacted.saturating_add(1);
        }
    }
    compacted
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

/// Buffer-2 mass-spec compaction (`INV-MS-MCP-BUDGET-4`): caps `proteoform_matches <= 8` and
/// strips raw `peptides[]` while setting `mass_spec_resource_uri` strictly when a handle exists
/// (`None` under `AuditHandlePolicy::Disabled`). Returns `true` if any payload bytes were trimmed.
pub(crate) fn compact_mass_spec_report_for_inline_budget(
    report: &mut ConstructAuditReportDto,
    raw_resource_uri: Option<String>,
) -> bool {
    let Some(ref mut ms_sec) = report.mass_spec else {
        return false;
    };
    let mut trimmed = false;
    for ch in &mut ms_sec.chains {
        let Some(ref mut analysis) = ch.analysis else {
            continue;
        };
        if analysis.proteoform_matches.len()
            > pvault_core::biophysics::MAX_PROTEOFORM_MATCHES_MCP_INLINE
        {
            analysis
                .proteoform_matches
                .truncate(pvault_core::biophysics::MAX_PROTEOFORM_MATCHES_MCP_INLINE);
            trimmed = true;
        }
        if let Some(ref mut dig) = analysis.digest
            && !dig.peptides.is_empty()
        {
            dig.peptides.clear();
            dig.peptides_truncated = true;
            trimmed = true;
        }
    }
    if trimmed {
        ms_sec.mass_spec_resource_uri = raw_resource_uri;
    }
    trimmed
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
    let dms_all_single_mutants = report
        .dms_window
        .as_ref()
        .filter(|d| !d.all_single_mutants.is_empty())
        .map(|d| Arc::from(d.all_single_mutants.as_slice()));
    store.insert_with_policy_and_dms(
        policy,
        report.vault.clone(),
        cluster_id,
        report.chains.len(),
        raw_json,
        dms_all_single_mutants,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle_store::AuditReportStore;
    use pvault_audit::{AuditConflictDto, ChainViabilityDto};
    use serde_json::json;

    fn make_synthetic_report(
        num_chains: usize,
        message_pad_bytes: usize,
    ) -> ConstructAuditReportDto {
        let mut chains = Vec::with_capacity(num_chains);
        let mut conflicts = Vec::new();
        for idx in 0..num_chains {
            let cid = u32::try_from(idx + 1).expect("chain id");
            let mut ch = ChainViabilityDto::new_stub(
                cid,
                None,
                format!("CHAIN_{cid}_{}", "X".repeat(80)),
                250,
                EvidenceCoverageDto::default(),
            );
            ch.matched_accession = Some(format!("P{cid:05}"));
            ch.matched_seq_id = Some(cid);
            ch.cluster_id = Some(10);
            ch.family_name = Some("TestFam".to_owned());
            ch.cluster_neff = Some(42.0);
            ch.homolog_count = 100;
            ch.max_hydro_19 = Some(0.5);
            ch.gravy = Some(-0.2);
            ch.cys_count = 2;
            ch.aliphatic_index = Some(82.0);
            ch.primary_template = Some("1ABC_A".to_owned());
            chains.push(ch);
            conflicts.push(AuditConflictDto::for_chain(
                cid,
                Vec::new(),
                AuditConflictCode::DisulfideInCytosolic,
                format!(
                    "Chain #{cid} cytosolic disulfide {}",
                    "a".repeat(message_pad_bytes)
                ),
            ));
        }
        ConstructAuditReportDto {
            vault: Some("sprot2503".to_owned()),
            evidence_coverage: EvidenceCoverageDto::default(),
            detected_conflicts: conflicts.len(),
            observation_count: 0,
            skipped_count: 0,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: None,
            novelty_status: ConstructNoveltyStatus::None,
            paired_species_count: 0,
            operon_pair_count: 0,
            compartment_conflict: false,
            compartment_summary: String::new(),
            complex_buffer_audit: None,
            covalent_complex_components: Vec::new(),
            cofactors: Vec::new(),
            shared_pdb_assemblies: Vec::new(),
            conflicts,
            observations: Vec::new(),
            skipped: Vec::new(),
            chains,
            batch_leaderboard_meta: None,
            batch_leaderboard: None,
            dms_window: None,
            dna: None,
            ..ConstructAuditReportDto::default()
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
            drill_down: BTreeMap::new(),
            report: rep,
        };
        let decision = evaluate_inline_or_spill(&inline, AuditDetailLevel::Standard, &json!(1))
            .expect("decision");
        match decision {
            AuditWireDecision::InlineUntouched(val) => {
                assert_eq!(val["chains"].as_array().expect("chains").len(), 2);
                assert_eq!(val["conflicts"].as_array().expect("conflicts").len(), 2);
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
            drill_down: BTreeMap::new(),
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
        assert!(drill_map.contains_key("findings"));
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

    fn make_evidence_bloated_report(num_conflicts: usize) -> ConstructAuditReportDto {
        use pvault_core::biophysics::{CalibratedDiagnosticEvidence, DiagnosticEvidenceTermDto};

        let mut rep = make_synthetic_report(2, 24);
        rep.conflicts.clear();
        for idx in 0..num_conflicts {
            let cid = u32::try_from((idx % 2) + 1).expect("cid");
            let terms: Vec<DiagnosticEvidenceTermDto> = (0..4)
                .map(|t| DiagnosticEvidenceTermDto {
                    source: format!("term_src_{t}"),
                    delta_log_odds: 1.25 - 0.2 * (t as f32),
                    detail: format!(
                        "Calibrated evidence contribution #{t} for conflict {idx}: {}",
                        "x".repeat(120)
                    ),
                })
                .collect();
            rep.conflicts.push(
                AuditConflictDto::for_chain(
                    cid,
                    Vec::new(),
                    AuditConflictCode::TmInCytosolic,
                    format!("Predicted TM helix #{idx} detected in cytosolic intent."),
                )
                .with_calibrated_evidence(CalibratedDiagnosticEvidence {
                    posterior_probability: Some(0.94),
                    evidence_terms: terms,
                }),
            );
        }
        rep.detected_conflicts = rep.conflicts.len();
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
            drill_down: BTreeMap::new(),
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

        // All 12 conflicts and calibrated posterior_probability remain 100% intact inline!
        let inline_conflicts = stage1_val["conflicts"]
            .as_array()
            .expect("inline conflicts");
        assert_eq!(inline_conflicts.len(), 12);
        for c in inline_conflicts {
            assert_eq!(c["posterior_probability"], json!(0.94));
            assert!(
                c.get("evidence_terms").is_none(),
                "Stage-1 must strip evidence_terms inline"
            );
        }

        // Meanwhile, `pvault://audit/@a_xxxx/findings` drill-down preserves full `evidence_terms` 100% intact!
        let drill_uri = format!("pvault://audit/@{handle}/findings?limit=5");
        let drill_res = crate::resources::read_audit_resource_payload(&mut store, &drill_uri)
            .expect("drill-down findings resource");
        let drill_text = drill_res["contents"][0]["text"].as_str().expect("text");
        let drill_json: Value = serde_json::from_str(drill_text).expect("parse drilldown");
        let drill_conflicts = drill_json["conflicts"].as_array().expect("drill conflicts");
        assert_eq!(drill_conflicts.len(), 5);
        for c in drill_conflicts {
            assert_eq!(c["posterior_probability"], json!(0.94));
            assert_eq!(
                c["evidence_terms"].as_array().expect("terms").len(),
                4,
                "Full evidence_terms must remain 100% intact in pvault://audit/@a_xxxx/findings drill-down"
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
        rep.conflicts[0].posterior_probability = Some(0.88);
        rep.conflicts[0].evidence_terms =
            vec![pvault_core::biophysics::DiagnosticEvidenceTermDto {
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
            drill_down: BTreeMap::new(),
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
            met1_excised_mono_da: Some(8428.5762),
            met1_excised_avg_da: Some(8433.6492),
            pyroglu_mono_da: None,
            pyroglu_avg_da: None,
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
        rep.conflicts.clear();
        rep.detected_conflicts = 0;
        rep.skipped_count = 1;
        rep.skipped.push(pvault_audit::SkippedCheckDto::for_chain(
            1,
            AuditSkippedCode::DnaOptimizationSkipped,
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
        assert!(summary_val.get("status").is_none());
        assert_eq!(summary_val["summary_counts"]["skipped_count"], json!(1));
        assert!(
            summary_val["top_skipped_codes"]
                .as_array()
                .expect("top_skipped_codes")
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
            fitness_source: FitnessSource::PvvepDual3dEvo,
            msa_neff: Some(42.0),
            vep_model: Some("PVVEP08".to_owned()),
            multi_mutant_mode: None,
            epistemic_note: None,
            score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
            score_thresholds_nats: Some(pvault_core::epistasis::ScoreThresholdsNatsDto::canonical()),
            site_legend: None,
        });
        rep.batch_leaderboard = Some(
            (0..count)
                .map(|idx| ConstructBatchRankEntry {
                    rank: Some(u32::try_from(idx + 1).expect("rank")),
                    construct_idx: u16::try_from(idx).expect("idx"),
                    construct_label: format!("V{idx:02}_S100R"),
                    status: BatchVariantStatus::Scored,
                    mutated_sites: 1,
                    composite_score: Some(1.25 - (idx as f32) * 0.05),
                    evo_delta_e: Some(0.8),
                    delta_e_epistatic: Some(-0.1),
                    delta_e_epi_struct3d: None,
                    delta_e_epi_evo: None,
                    struct3d_delta_e: Some(0.55),
                    ultraconserved_violations: 1,
                    effect_class: Some(MutationalEffectClass::FavoredConsensus3d),
                    unscored_positions: Vec::new(),
                    primary_edit: None,
                    site: Some("100:buried".to_owned()),
                    delta_mass_da: Some(69.0691),
                    breaks_3d_disulfide: false,
                    struct3d_status: None,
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
            drill_down: BTreeMap::new(),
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
            assert_eq!(
                row["effect_class"],
                json!("favored_consensus_3d"),
                "{surface}"
            );
            assert_eq!(row["ultraconserved_violations"], json!(1), "{surface}");
            for forbidden in ["label", "score", "effect", "violations"] {
                assert!(
                    row.get(forbidden).is_none(),
                    "{surface} must never emit legacy renamed key '{forbidden}': {row}"
                );
            }
        }
    }

    fn make_synthetic_dms_report(n_singles: usize) -> ConstructAuditReportDto {
        use pvault_core::epistasis::{DmsSingleMutantEntry, DmsWindowTarget, FitnessSource};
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
                    evo_delta_e: Some(1.1),
                    delta_e_epistatic: Some(0.2),
                    struct3d_delta_e: Some(0.7),
                    ultraconserved: false,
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
            beneficial_single_count: Some(
                u32::try_from(singles.iter().filter(|m| m.composite_score > 0.0).count())
                    .unwrap_or(u32::MAX),
            ),
            max_entries_per_site: pvault_core::epistasis::MAX_DMS_SINGLES_PER_SITE_U8,
            rank_note: None,
            mutable_columns_count: 20,
            locked_columns_count: 0,
            locked_positions: Vec::new(),
            unaligned_positions: Vec::new(),
            top_single_mutants: singles.clone(),
            most_deleterious_sites: Vec::new(),
            all_single_mutants: singles,
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            score_unit: Some(
                pvault_core::epistasis::BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned(),
            ),
            oxidizing_redox_cys_note: None,
        });
        rep
    }

    #[test]
    fn spilled_dms_summary_populates_dms_drilldown_and_reads_lossless_under_16k() {
        let rep = make_synthetic_dms_report(48);
        let full_resp = McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            drill_down: BTreeMap::new(),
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
            Some(48)
        );
        assert_eq!(dms_body["has_more"], json!(false));
    }

    fn make_wave13_full_spectrum_dms_report(total_count: usize) -> ConstructAuditReportDto {
        use pvault_core::epistasis::{
            DmsSingleMutantEntry, DmsWindowTarget, FitnessSource,
            finalize_dms_single_mutant_spectrum,
        };
        use pvault_core::types::{ConstructPos1, ConstructSpan1};

        let mut raw_singles = Vec::with_capacity(total_count);
        for i in 0..total_count {
            let pos = u16::try_from(64 + (i / 19)).expect("pos");
            let score = if i == 0 {
                0.731_234_5_f32
            } else {
                -((i as f32) * 0.041_234_5)
            };
            raw_singles.push(DmsSingleMutantEntry {
                rank: 0,
                construct_pos: ConstructPos1::new(pos),
                centroid_col: None,
                wt_aa: 'A',
                mut_aa: 'V',
                mutation_code: format!("A{pos}V"),
                composite_score: score,
                evo_delta_e: Some(score),
                delta_e_epistatic: Some(0.0),
                struct3d_delta_e: Some(score * 0.5),
                ultraconserved: false,
                redox_cys_warning: false,
            });
        }
        let spectrum = finalize_dms_single_mutant_spectrum(raw_singles, 16);
        assert_eq!(spectrum.evaluated_single_mutants as usize, total_count);
        assert_eq!(spectrum.beneficial_single_count, 1);
        assert_eq!(spectrum.top_single_mutants.len(), 1);
        assert_eq!(spectrum.all_single_mutants.len(), total_count);

        let mut rep = make_synthetic_report(1, 32);
        rep.dms_window = Some(WindowedDmsReport {
            target: DmsWindowTarget::Construct {
                span: ConstructSpan1::from_raw_1based(64, 78).expect("span"),
            },
            centroid_span: None,
            window_cols: 15,
            evaluated_single_mutants: spectrum.evaluated_single_mutants,
            beneficial_single_count: Some(spectrum.beneficial_single_count),
            max_entries_per_site: pvault_core::epistasis::MAX_DMS_SINGLES_PER_SITE_U8,
            rank_note: spectrum.rank_note,
            mutable_columns_count: 12,
            locked_columns_count: 3,
            locked_positions: vec![68, 71, 75],
            unaligned_positions: Vec::new(),
            top_single_mutants: spectrum.top_single_mutants,
            most_deleterious_sites: spectrum.most_deleterious_sites,
            all_single_mutants: spectrum.all_single_mutants,
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            score_unit: Some(
                pvault_core::epistasis::BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned(),
            ),
            oxidizing_redox_cys_note: None,
        });
        rep
    }

    #[test]
    fn wave13_dms_drilldown_pages_full_spectrum_including_deleterious_under_16k() {
        use pvault_core::epistasis::DmsSingleMutantEntry;

        let rep = make_wave13_full_spectrum_dms_report(228);
        let full_resp = McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            drill_down: BTreeMap::new(),
            report: rep.clone(),
        };
        let (inline_val, full_raw) = serialize_normalized_audit_json(&full_resp).expect("full raw");
        assert!(inline_val["dms_window"].get("all_single_mutants").is_none());
        assert_eq!(
            inline_val["dms_window"]["beneficial_single_count"],
            json!(1)
        );
        assert_eq!(
            inline_val["dms_window"]["top_single_mutants"]
                .as_array()
                .map(Vec::len),
            Some(1)
        );

        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            Some(10),
            Arc::from(full_raw.as_str()),
        )
        .expect("handle");
        assert!(
            store.total_bytes()
                >= (full_raw.len() + 228 * core::mem::size_of::<DmsSingleMutantEntry>()) as u64
        );

        let mut collected = Vec::new();
        let mut offset = 0usize;
        loop {
            let uri = format!("pvault://audit/@{handle}/dms?offset={offset}&limit=64");
            let dms_res = crate::resources::read_audit_resource_payload(&mut store, &uri)
                .expect("read dms page");
            assert!(
                serde_json::to_string(&dms_res).expect("ser").len() < crate::MAX_MCP_RESPONSE_BYTES
            );
            let body: Value =
                serde_json::from_str(dms_res["contents"][0]["text"].as_str().expect("text"))
                    .expect("parse body");
            assert_eq!(body["total_single_count"], json!(228));
            assert_eq!(body["beneficial_single_count"], json!(1));
            let rows = body["dms_window"]["top_single_mutants"]
                .as_array()
                .expect("rows");
            assert!(!rows.is_empty());
            collected.extend(rows.iter().cloned());
            if body["has_more"] == json!(false) {
                break;
            }
            offset =
                usize::try_from(body["next_offset"].as_u64().expect("next_offset")).expect("usize");
        }
        assert_eq!(collected.len(), 228);
        assert!(collected[0]["composite_score"].as_f64().expect("score") > 0.0);
        assert!(
            collected.last().expect("last")["composite_score"]
                .as_f64()
                .expect("score")
                < -5.0
        );
    }

    #[test]
    fn wave8_inline_trim_strips_complex_buffer_curves_and_compacts_batch_parent() {
        use pvault_audit::CovalentComplexBufferComponentDto;
        use pvault_core::biophysics::evaluate_isoelectric_buffer_audit;

        let mut rep = make_synthetic_report(2, 16);
        let buf = evaluate_isoelectric_buffer_audit(&[
            pvault_core::types::Residue::K,
            pvault_core::types::Residue::D,
            pvault_core::types::Residue::A,
        ])
        .expect("canonical buffer");
        assert!(buf.charge_curve_ph55_95.is_some());
        rep.complex_buffer_audit = Some(buf);
        rep.covalent_complex_components = vec![CovalentComplexBufferComponentDto {
            member_chain_ids: vec![1, 2],
            buffer_audit: buf,
        }];

        let stripped_non_batch = apply_default_mcp_inline_trim(
            &mut rep,
            McpAuditInlineTrimConfig {
                explicit_include_epistasis: false,
                compact_batch_or_dms_parent: false,
            },
        );
        assert!(!stripped_non_batch);
        assert!(
            rep.complex_buffer_audit
                .as_ref()
                .is_some_and(|b| b.charge_curve_ph55_95.is_none())
        );
        assert!(
            rep.covalent_complex_components[0]
                .buffer_audit
                .charge_curve_ph55_95
                .is_none()
        );

        let stripped_batch = apply_default_mcp_inline_trim(
            &mut rep,
            McpAuditInlineTrimConfig {
                explicit_include_epistasis: false,
                compact_batch_or_dms_parent: true,
            },
        );
        assert!(stripped_batch);
        assert!(rep.complex_buffer_audit.is_none());
        assert!(rep.covalent_complex_components.is_empty());
    }

    #[test]
    fn commit2_mcp_inline_trim_clears_dead_epistasis_gating_mode_when_fitness_absent() {
        use pvault_core::epistasis::{ConstructFitnessSummary, EpistasisGatingMode, FitnessSource};

        let mut rep = make_synthetic_report(3, 16);
        // Chain 0: no construct_fitness, epistasis stripped -> epistasis_gating_mode and
        // contact provenance must clear to None in lockstep (`INV-F2-CONTACT3D-PROVENANCE-3`).
        rep.chains[0].construct_fitness = None;
        rep.chains[0].epistasis_gating_mode = Some(EpistasisGatingMode::Contact3dGated);
        rep.chains[0].epistasis_contact_source =
            Some(pvault_audit::EpistasisContactSource::ClusterCentroid3d);
        rep.chains[0].epistasis_contact_template = Some("AF-P04637-F1".to_owned());
        // Chain 1: AnalyticalMsaFallback construct_fitness -> epistasis_gating_mode & contact provenance preserved.
        rep.chains[1].construct_fitness = Some(ConstructFitnessSummary {
            fitness_source: Some(FitnessSource::AnalyticalMsaFallback),
            ..ConstructFitnessSummary::default()
        });
        rep.chains[1].epistasis_gating_mode = Some(EpistasisGatingMode::Contact3dGated);
        rep.chains[1].epistasis_contact_source =
            Some(pvault_audit::EpistasisContactSource::ConstructTemplate3d);
        // Chain 2: PVVEP08 construct_fitness without ColumnEpistasisReport -> cleared (`INV-MCP-FID-2`).
        rep.chains[2].construct_fitness = Some(ConstructFitnessSummary {
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            ..ConstructFitnessSummary::default()
        });
        rep.chains[2].epistasis_gating_mode = Some(EpistasisGatingMode::Contact3dGated);
        rep.chains[2].epistasis_contact_source =
            Some(pvault_audit::EpistasisContactSource::ConstructTemplate3d);

        apply_default_mcp_inline_trim(
            &mut rep,
            McpAuditInlineTrimConfig {
                explicit_include_epistasis: false,
                compact_batch_or_dms_parent: false,
            },
        );
        assert_eq!(rep.chains[0].epistasis, None);
        assert_eq!(rep.chains[0].epistasis_gating_mode, None);
        assert_eq!(rep.chains[0].epistasis_contact_source, None);
        assert_eq!(rep.chains[0].epistasis_contact_template, None);
        assert_eq!(
            rep.chains[1].epistasis_gating_mode,
            Some(EpistasisGatingMode::Contact3dGated)
        );
        assert_eq!(
            rep.chains[1].epistasis_contact_source,
            Some(pvault_audit::EpistasisContactSource::ConstructTemplate3d)
        );
        assert_eq!(rep.chains[2].epistasis_gating_mode, None);
        assert_eq!(rep.chains[2].epistasis_contact_source, None);
    }

    #[test]
    fn rm181_mcp_executive_summary_surfaces_decomposed_vep_fitness_and_stays_under_budget() {
        let mut rep = make_synthetic_report(1, 200);
        rep.chains[0].construct_fitness = Some(ConstructFitnessSummary {
            mutated_positions: 2,
            delta_e_indep: -1.25,
            delta_e_epistatic: 0.45,
            delta_e_epi_struct3d: Some(0.15),
            delta_e_epi_evo: Some(0.30),
            delta_e_total: -0.80,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession: Some("P04637".to_owned()),
            reference_pct_id: 99.0,
            struct3d_delta_e: Some(-0.60),
            evo_delta_e: Some(-0.90),
            fitness_source: Some(pvault_core::epistasis::FitnessSource::PvvepDual3dEvo),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        });
        let summary_val = build_executive_summary_under_budget(
            &rep,
            None,
            AuditSummaryReason::RequestedSummary,
            AuditSpillPointers {
                report_handle: None,
                report_path: Some("/tmp/audit.json".to_owned()),
                download_url: None,
                report_bytes: 12_345,
            },
            &serde_json::json!(1),
        )
        .expect("summary under budget");
        let wrapped = wrap_lossless_tool_call_response(
            serde_json::json!(1),
            summary_val.clone(),
            MAX_MCP_AUDIT_SUMMARY_BYTES,
        )
        .expect("wrap")
        .expect("fits under 6144 B ceiling");
        assert!(serde_json::to_string(&wrapped).expect("ser").len() <= MAX_MCP_AUDIT_SUMMARY_BYTES);
        let vf = &summary_val["chains"][0]["vep_fitness"];
        assert_eq!(vf["additive_delta_e"], serde_json::json!(-1.25));
        assert_eq!(vf["epistatic_delta_e"], serde_json::json!(0.45));
        assert_eq!(vf["delta_e_epi_struct3d"], serde_json::json!(0.15));
        assert_eq!(vf["delta_e_epi_evo"], serde_json::json!(0.3));
        assert_eq!(vf["total_delta_e"], serde_json::json!(-0.8));
        assert_eq!(vf["struct3d_delta_e"], serde_json::json!(-0.6));
        assert_eq!(vf["evo_delta_e"], serde_json::json!(-0.9));
        assert!(vf.get("top_stabilizing").is_none());
        assert!(vf.get("top_compensatory_pairs").is_none());
    }

    #[test]
    fn batch_leaderboard_overflow_preserves_head_and_tail_and_transitions_head_only() {
        let rep = make_synthetic_batch_report(40);
        let (rows, omitted, mode) = build_compact_leaderboard_rows(&rep);
        assert_eq!(rows.len(), MAX_SUMMARY_INLINE_LEADERBOARD_ROWS);
        assert_eq!(omitted, 24);
        assert_eq!(mode, Some(LeaderboardTruncationMode::HeadAndTail));
        // Top 8 head rows (V00..V07) followed by bottom 8 tail rows (V32..V39).
        assert_eq!(rows[0].construct_label, "V00_S100R");
        assert_eq!(rows[7].construct_label, "V07_S100R");
        assert_eq!(rows[8].construct_label, "V32_S100R");
        assert_eq!(rows[15].construct_label, "V39_S100R");

        // Tight budget middle-out trimming preserves both extremes down to len == 2,
        // transitions to HeadOnly at len == 1, and clears to None at len == 0.
        let mut summary = McpAuditExecutiveSummaryResponse {
            vault: None,
            cluster_id: None,
            summary_reason: AuditSummaryReason::PayloadExceededBudget,
            audit_scope: rep.audit_scope,
            audit_checks: rep.audit_checks,
            unchecked_modalities: Vec::new(),
            template_caveats: Vec::new(),
            evidence_coverage: rep.evidence_coverage,
            intent: rep.intent,
            host: rep.host,
            novelty_status: rep.novelty_status,
            chain_count: 1,
            summary_counts: AuditSummaryCountsDto {
                conflicts: 0,
                partial_checks: 0,
                not_evaluated_checks: 0,
                observations: 0,
                skipped: 0,
            },
            top_conflict_codes: Vec::new(),
            top_observation_codes: Vec::new(),
            top_skipped_codes: Vec::new(),
            chains: Vec::new(),
            omitted_chains_count: 0,
            batch_leaderboard_meta: None,
            batch_leaderboard: rows,
            omitted_leaderboard_count: omitted,
            leaderboard_truncation_mode: mode,
            dms_window: None,
            omitted_dms_count: 0,
            mass_spec_summary: None,
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: 12_000,
            drill_down: BTreeMap::new(),
        };
        while summary.batch_leaderboard.len() > 2 {
            assert!(trim_one_executive_summary_entry(&mut summary));
            assert_eq!(
                summary.leaderboard_truncation_mode,
                Some(LeaderboardTruncationMode::HeadAndTail)
            );
            assert_eq!(summary.batch_leaderboard[0].construct_label, "V00_S100R");
            assert_eq!(
                summary
                    .batch_leaderboard
                    .last()
                    .expect("tail")
                    .construct_label,
                "V39_S100R"
            );
        }
        assert!(trim_one_executive_summary_entry(&mut summary));
        assert_eq!(summary.batch_leaderboard.len(), 1);
        assert_eq!(summary.batch_leaderboard[0].construct_label, "V00_S100R");
        assert_eq!(
            summary.leaderboard_truncation_mode,
            Some(LeaderboardTruncationMode::HeadOnly)
        );
        assert!(trim_one_executive_summary_entry(&mut summary));
        assert!(summary.batch_leaderboard.is_empty());
        assert_eq!(summary.leaderboard_truncation_mode, None);
    }

    #[test]
    fn metal_coordinated_residues_wire_json_caps_at_32_while_in_memory_remains_untruncated() {
        use pvault_3d::{MAX_REPORTED_CYS_AUDIT_ENTRIES, SpatialConservationSummaryDto};
        use pvault_audit::ChainSurfaceAuditDto;
        use pvault_core::types::{Canonical, CanonicalPos1};

        let mut sc = SpatialConservationSummaryDto::<Canonical>::empty();
        sc.metal_coordinated_residues = (1u16..=40)
            .map(|p| CanonicalPos1::new(p).expect("nonzero"))
            .collect();
        sc.metal_coordinated_cysteines_count = 40;
        let sc_val = serde_json::to_value(&sc).expect("serialize SpatialConservationSummaryDto");
        assert_eq!(sc.metal_coordinated_residues.len(), 40);
        assert_eq!(
            sc_val["metal_coordinated_residues"]
                .as_array()
                .map(Vec::len),
            Some(MAX_REPORTED_CYS_AUDIT_ENTRIES)
        );
        assert_eq!(sc_val["metal_coordinated_cysteines_count"], json!(40));

        sc.clear_cysteine_and_surface_details();
        let sc_cleared = serde_json::to_value(&sc).expect("serialize cleared");
        assert!(sc_cleared.get("metal_coordinated_residues").is_none());

        let surf = ChainSurfaceAuditDto {
            metal_coordinated_cysteines_count: 40,
            metal_coordinated_residues: (1u16..=40)
                .map(|p| ConstructPos1::new(p).expect("nonzero"))
                .collect(),
            ..ChainSurfaceAuditDto::default()
        };
        let surf_val = serde_json::to_value(&surf).expect("serialize ChainSurfaceAuditDto");
        assert_eq!(surf.metal_coordinated_residues.len(), 40);
        assert_eq!(
            surf_val["metal_coordinated_residues"]
                .as_array()
                .map(Vec::len),
            Some(MAX_REPORTED_CYS_AUDIT_ENTRIES)
        );
    }

    fn make_synthetic_subloc_report() -> ConstructAuditReportDto {
        use pvault_core::biophysics::pvtopo::{
            Loc10Prediction, LocMotifSpan, MemAssoc4Prediction, MembraneAssociationKind,
            SubcellularCompartment,
        };

        let mut loc10 = Loc10Prediction::default();
        loc10.probs[SubcellularCompartment::Nucleus.index()] = 0.91;
        loc10.probs[SubcellularCompartment::Cytoplasm.index()] = 0.44;
        loc10.probs[SubcellularCompartment::Mitochondrion.index()] = 0.35;
        loc10.motif_spans[SubcellularCompartment::Nucleus.index()] = Some(LocMotifSpan {
            start_1based: 18,
            end_1based: 32,
            attention_mass: 0.78,
        });
        loc10.motif_spans[SubcellularCompartment::Cytoplasm.index()] = Some(LocMotifSpan {
            start_1based: 60,
            end_1based: 74,
            attention_mass: 0.31,
        });
        let mut mem4 = MemAssoc4Prediction::default();
        mem4.probs[MembraneAssociationKind::Soluble.index()] = 0.96;
        mem4.probs[MembraneAssociationKind::Peripheral.index()] = 0.08;

        let full_subloc = SubcellularLocalizationDto::from_pvtopo_predictions(&loc10, &mem4, 250);
        assert_eq!(full_subloc.top_compartments.len(), 3);
        assert_eq!(full_subloc.compartments.len(), 10);
        assert_eq!(full_subloc.membrane_associations.len(), 4);

        let mut rep = make_synthetic_report(1, 32);
        rep.chains[0].subcellular_localization = Some(full_subloc);
        rep
    }

    #[test]
    fn rm197_mcp_subcellular_localization_batch_strip_and_stage2l_compaction() {
        let rep = make_synthetic_subloc_report();

        // 1. Batch/DMS parent trim strips subcellular_localization completely.
        let mut batch_clone = rep.clone();
        let stripped = apply_default_mcp_inline_trim(
            &mut batch_clone,
            McpAuditInlineTrimConfig {
                explicit_include_epistasis: false,
                compact_batch_or_dms_parent: true,
            },
        );
        assert!(stripped);
        assert!(batch_clone.chains[0].subcellular_localization.is_none());

        // 2. Stage-2l inline compaction reduces full 10+4 vectors to compact <= 2 top_compartments.
        let mut stage2l_clone = rep;
        assert_eq!(
            compact_subcellular_localization_for_inline_budget(&mut stage2l_clone),
            1
        );
        let stage2l_loc = stage2l_clone.chains[0]
            .subcellular_localization
            .as_ref()
            .expect("compacted subloc retained");
        assert_eq!(stage2l_loc.top_compartments.len(), 2);
        assert!(stage2l_loc.compartments.is_empty());
        assert!(stage2l_loc.membrane_associations.is_empty());
    }

    #[test]
    fn rm197_mcp_subcellular_localization_executive_summary_and_lossless_chain_view() {
        let rep = make_synthetic_subloc_report();
        let canonical = McpAuditInlineResponse {
            cluster_id: Some(10),
            report_handle: None,
            report_path: None,
            download_url: None,
            report_bytes: None,
            drill_down: BTreeMap::new(),
            report: rep.clone(),
        };
        let (_, canonical_raw) =
            serialize_normalized_audit_json(&canonical).expect("ser canonical");
        let mut store = AuditReportStore::new();
        let handle = maybe_register_audit_handle(
            AuditHandlePolicy::Enabled,
            &mut store,
            &rep,
            Some(10),
            Arc::from(canonical_raw.clone()),
        )
        .expect("handle registered");

        let summary_val = build_executive_summary_under_budget(
            &rep,
            Some(10),
            AuditSummaryReason::PayloadExceededBudget,
            AuditSpillPointers {
                report_handle: Some(handle),
                report_path: None,
                download_url: None,
                report_bytes: canonical_raw.len(),
            },
            &json!(1),
        )
        .expect("summary under budget");
        let sl = &summary_val["chains"][0]["subcellular_localization"];
        assert_eq!(
            sl["top_compartments"].as_array().map(Vec::len),
            Some(2),
            "Executive Summary caps top_compartments at 2"
        );
        assert_eq!(sl["membrane_association"], json!("soluble"));
        assert_eq!(sl["motif_span"], json!({"start": 18, "end": 32}));
        let sl_bytes = serde_json::to_string(sl).expect("sl json").len();
        assert!(
            sl_bytes <= 220,
            "compact Executive Summary subcellular_localization must stay compact, got {sl_bytes} B: {sl}"
        );

        let chain_uri = format!("pvault://audit/@{handle}/chain/1");
        let chain_res = crate::resources::read_audit_resource_payload(&mut store, &chain_uri)
            .expect("chain view");
        let chain_text = chain_res["contents"][0]["text"]
            .as_str()
            .expect("chain resource text");
        let chain_doc: Value = serde_json::from_str(chain_text).expect("parse chain json");
        let full_loc = &chain_doc["chain"]["subcellular_localization"];
        assert_eq!(full_loc["compartments"].as_array().map(Vec::len), Some(10));
        assert_eq!(
            full_loc["membrane_associations"].as_array().map(Vec::len),
            Some(4)
        );
        assert_eq!(
            full_loc["compartments"][1]["motif_span"],
            json!({"start": 18, "end": 32})
        );
        assert_eq!(
            full_loc["compartments"][0]["motif_span"],
            json!({"start": 60, "end": 74})
        );
    }

    #[test]
    fn lane_b_summary_emits_mature_fields_cofactors_score_unit_and_site_legend() {
        use pvault_core::biophysics::CleavageMatureProfileDto;
        use pvault_core::epistasis::{BatchLeaderboardMeta, BatchRankingMode, FitnessSource};

        let mut rep = make_synthetic_batch_report(4);
        rep.batch_leaderboard_meta = Some(BatchLeaderboardMeta {
            ranking_mode: BatchRankingMode::ParentAnchored,
            fitness_source: FitnessSource::PvvepDual3dEvo,
            msa_neff: Some(42.0),
            vep_model: Some("PVVEP08".to_owned()),
            multi_mutant_mode: None,
            epistemic_note: None,
            score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
            score_thresholds_nats: Some(pvault_core::epistasis::ScoreThresholdsNatsDto::canonical()),
            site_legend: Some(BatchLeaderboardMeta::SITE_LEGEND.to_owned()),
        });
        rep.chains[0].signal_peptide_cleavage_pos = ConstructPos1::new(21);
        rep.chains[0].cleavage_profile = Some(CleavageMatureProfileDto {
            mature_len: 180,
            mature_mw_da: Some(20_123.5),
            ..Default::default()
        });
        rep.chains[0].cofactors = ["HEM", "ZN", "HEM"]
            .into_iter()
            .map(|lbl| {
                pvault_audit::CofactorAnnotationDto::new(
                    lbl,
                    pvault_audit::CofactorClass::ProstheticMetalOrRedox,
                    pvault_audit::CofactorProvenance::PdbHolo,
                    true,
                )
            })
            .collect();

        let summary = build_executive_summary_under_budget(
            &rep,
            Some(0),
            AuditSummaryReason::PayloadExceededBudget,
            AuditSpillPointers {
                report_handle: None,
                report_path: None,
                download_url: None,
                report_bytes: 30_000,
            },
            &json!(1),
        )
        .expect("build summary");
        let ch = &summary["chains"][0];
        assert_eq!(ch["mature_len"], json!(180));
        assert_eq!(ch["mature_mw_da"], json!(20_123.5));
        assert_eq!(ch["signal_peptide_cleavage_pos"], json!(21));
        assert_eq!(ch["cofactors"], json!(["HEM", "ZN"]));
        assert_eq!(
            summary["batch_leaderboard_meta"]["score_unit"],
            json!("calibrated_nats")
        );
        assert!(
            summary["batch_leaderboard_meta"]["site_legend"]
                .as_str()
                .is_some_and(|s| s.contains("surf/bnd/core") && s.contains("iface:"))
        );
        assert!(serde_json::to_string(&summary).unwrap().len() <= MAX_MCP_AUDIT_SUMMARY_BYTES);
    }

    #[test]
    fn lane_b_summary_fails_closed_on_mature_reduced_without_cleavage_profile() {
        use pvault_core::biophysics::{ConstructExactMassProfileDto, ExactMassSummaryDto};

        let mut rep = make_synthetic_report(1, 0);
        rep.chains[0].exact_mass = Some(ConstructExactMassProfileDto {
            expressed: ExactMassSummaryDto {
                monoisotopic_da: 10_000.0,
                average_da: 10_010.0,
                formula: "C100H150N30O30".to_owned(),
            },
            mature_reduced: Some(ExactMassSummaryDto {
                monoisotopic_da: 8_000.0,
                average_da: 8_008.0,
                formula: "C80H120N24O24".to_owned(),
            }),
            met1_excised_mono_da: None,
            met1_excised_avg_da: None,
            pyroglu_mono_da: None,
            pyroglu_avg_da: None,
        });
        let fc_summary = build_executive_summary_under_budget(
            &rep,
            Some(0),
            AuditSummaryReason::PayloadExceededBudget,
            AuditSpillPointers {
                report_handle: None,
                report_path: None,
                download_url: None,
                report_bytes: 30_000,
            },
            &json!(1),
        )
        .expect("fail-closed summary");
        assert!(fc_summary["chains"][0].get("mature_len").is_none());
        assert!(fc_summary["chains"][0].get("mature_mw_da").is_none());
    }
}
