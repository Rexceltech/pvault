//! Typed MCP Wire Envelope and Deterministic `< 4,096 B` (`INV-5.1`) Compaction
//! for `pvault_evaluate_construct` (`pvault_mcp::tools::construct_wire`).

use crate::compaction::{MAX_MCP_RESPONSE_BYTES, ToolEnvelopeMode};
use pvault_core::biophysics::{
    ChemicalDegradationSiteDto, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, NDegronAuditDto, SolubleCoreCropDto, TerminalBoundaryCapAuditDto,
};
use pvault_query::reader::{
    ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary, EpistasisGatingMode,
    WindowedDmsReport,
};
use pvault_query::service::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditReportDto, ConstructColumnViolationDto,
    ConstructDiagnosticItemDto, ConstructNoveltyStatus, ConstructRescueReportDto,
    OrthologBackupDto, SharedPdbAssemblyDto, SynthesizedConstructVariantDto,
};
use serde::Serialize;
use serde_json::Value;

/// Canonical typed MCP response envelope flattening [`ConstructAuditReportDto`] (`INV-AUDIT-PARITY-3`, `INV-5.1`).
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpEvaluateConstructResponse {
    pub(super) vault: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cluster_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) chain_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) batch_evaluated_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) exported_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) exported_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) download_url: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) preview_truncated: bool,
    #[serde(flatten)]
    pub(super) report: McpAuditReportWire,
}

impl McpEvaluateConstructResponse {
    pub(super) fn from_report(
        vault: String,
        cluster_id: Option<u32>,
        report: ConstructAuditReportDto,
    ) -> Self {
        let batch_evaluated_count = report.batch_leaderboard.as_ref().map(Vec::len);
        Self {
            vault,
            cluster_id,
            chain_count: None,
            batch_evaluated_count,
            output_path: None,
            exported_path: None,
            exported_bytes: None,
            download_url: None,
            preview_truncated: false,
            report: McpAuditReportWire::from(report),
        }
    }
}

/// Typed wire mirror of [`CleavageMatureProfileDto`] allowing Stage 2 inline omission of
/// duplicate `mature_n_degron` under strict `< 4,096 B` (`INV-5.1`) compaction.
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpCleavageProfileWire {
    pub(super) detected_tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) protease_site: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cleavage_pos_1based: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) c_cleavage_pos_1based: Option<u16>,
    pub(super) mature_start_1based: u16,
    pub(super) mature_end_1based: u16,
    pub(super) target_core_start_1based: u16,
    pub(super) target_core_end_1based: u16,
    pub(super) expressed_len: u16,
    pub(super) expressed_mw_da: f32,
    pub(super) expressed_pi: f32,
    pub(super) expressed_charge_ph74: f32,
    pub(super) expressed_a280_molar: u32,
    pub(super) mature_len: u16,
    pub(super) mature_mw_da: f32,
    pub(super) mature_pi: f32,
    pub(super) mature_charge_ph74: f32,
    pub(super) mature_a280_molar: u32,
    pub(super) neo_n_terminus: char,
    pub(super) nt_pyroglutamate_risk: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) mature_n_degron: Option<NDegronAuditDto>,
}

impl From<CleavageMatureProfileDto> for McpCleavageProfileWire {
    fn from(p: CleavageMatureProfileDto) -> Self {
        Self {
            detected_tags: p.detected_tags,
            protease_site: p.protease_site,
            cleavage_pos_1based: p.cleavage_pos_1based,
            c_cleavage_pos_1based: p.c_cleavage_pos_1based,
            mature_start_1based: p.mature_start_1based,
            mature_end_1based: p.mature_end_1based,
            target_core_start_1based: p.target_core_start_1based,
            target_core_end_1based: p.target_core_end_1based,
            expressed_len: p.expressed_len,
            expressed_mw_da: p.expressed_mw_da,
            expressed_pi: p.expressed_pi,
            expressed_charge_ph74: p.expressed_charge_ph74,
            expressed_a280_molar: p.expressed_a280_molar,
            mature_len: p.mature_len,
            mature_mw_da: p.mature_mw_da,
            mature_pi: p.mature_pi,
            mature_charge_ph74: p.mature_charge_ph74,
            mature_a280_molar: p.mature_a280_molar,
            neo_n_terminus: p.neo_n_terminus,
            nt_pyroglutamate_risk: p.nt_pyroglutamate_risk,
            mature_n_degron: Some(p.mature_n_degron),
        }
    }
}

/// Typed wire mirror of [`ChainViabilityDto`] whose uncompacted serialization is 100% identical
/// to [`ChainViabilityDto`] while supporting typed Stage 2/3/4 sub-struct bounding (`INV-5.1`).
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpChainViabilityWire {
    pub(super) chain_index: usize,
    pub(super) chain_id: u32,
    pub(super) header: String,
    pub(super) seq_len: usize,
    pub(super) matched_accession: Option<String>,
    pub(super) matched_seq_id: Option<u32>,
    pub(super) cluster_id: Option<u32>,
    pub(super) family_name: Option<String>,
    pub(super) neff: f32,
    pub(super) homolog_count: usize,
    pub(super) has_signal_peptide: bool,
    pub(super) signal_peptide_cleavage_pos: Option<u16>,
    pub(super) tm_helices: u8,
    pub(super) coiled_coils: u8,
    pub(super) longest_idr: u8,
    pub(super) max_hydro_19: f32,
    pub(super) gravy: f32,
    pub(super) cys_count: u16,
    pub(super) aliphatic_index: f32,
    pub(super) net_charge_ph74: f32,
    pub(super) status: ConstructPreFlightStatus,
    pub(super) liability_motifs: Vec<String>,
    pub(super) compartment_hints: Vec<String>,
    pub(super) cofactor_hints: Vec<String>,
    pub(super) backup_orthologs: Vec<OrthologBackupDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cleavage_profile: Option<McpCleavageProfileWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) buffer_audit: Option<IsoelectricBufferAuditDto>,
    pub(super) chemical_liabilities: Vec<ChemicalDegradationSiteDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) boundary_cap_audit: Option<TerminalBoundaryCapAuditDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) soluble_core_crop: Option<SolubleCoreCropDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) recommended_variants: Vec<SynthesizedConstructVariantDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) violations: Vec<ConstructColumnViolationDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) construct_fitness: Option<ConstructFitnessSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) surface_audit: Option<ChainSurfaceAuditDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) construct_rescue: Option<ConstructRescueReportDto>,
}

impl From<ChainViabilityDto> for McpChainViabilityWire {
    fn from(c: ChainViabilityDto) -> Self {
        Self {
            chain_index: c.chain_index,
            chain_id: c.chain_id,
            header: c.header,
            seq_len: c.seq_len,
            matched_accession: c.matched_accession,
            matched_seq_id: c.matched_seq_id,
            cluster_id: c.cluster_id,
            family_name: c.family_name,
            neff: c.neff,
            homolog_count: c.homolog_count,
            has_signal_peptide: c.has_signal_peptide,
            signal_peptide_cleavage_pos: c.signal_peptide_cleavage_pos,
            tm_helices: c.tm_helices,
            coiled_coils: c.coiled_coils,
            longest_idr: c.longest_idr,
            max_hydro_19: c.max_hydro_19,
            gravy: c.gravy,
            cys_count: c.cys_count,
            aliphatic_index: c.aliphatic_index,
            net_charge_ph74: c.net_charge_ph74,
            status: c.status,
            liability_motifs: c.liability_motifs,
            compartment_hints: c.compartment_hints,
            cofactor_hints: c.cofactor_hints,
            backup_orthologs: c.backup_orthologs,
            cleavage_profile: Some(McpCleavageProfileWire::from(c.cleavage_profile)),
            buffer_audit: Some(c.buffer_audit),
            chemical_liabilities: c.chemical_liabilities,
            boundary_cap_audit: Some(c.boundary_cap_audit),
            soluble_core_crop: Some(c.soluble_core_crop),
            inter_domain_linkers: c.inter_domain_linkers,
            recommended_variants: c.recommended_variants,
            violations: c.violations,
            construct_fitness: c.construct_fitness,
            surface_audit: c.surface_audit,
            construct_rescue: c.construct_rescue,
        }
    }
}

/// Typed wire mirror of [`ConstructAuditReportDto`].
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpAuditReportWire {
    pub(super) status: ConstructPreFlightStatus,
    pub(super) error_count: usize,
    pub(super) warning_count: usize,
    pub(super) info_count: usize,
    pub(super) skipped_count: usize,
    pub(super) pass_count: usize,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) novelty_status: ConstructNoveltyStatus,
    pub(super) paired_species_count: usize,
    pub(super) operon_pair_count: usize,
    pub(super) compartment_conflict: bool,
    pub(super) compartment_summary: String,
    pub(super) cofactor_summary: Vec<String>,
    pub(super) shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub(super) diagnostics: Vec<ConstructDiagnosticItemDto>,
    pub(super) chains: Vec<McpChainViabilityWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) epistasis_gating_mode: Option<EpistasisGatingMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) epistasis: Option<ColumnEpistasisReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) dms_window: Option<WindowedDmsReport>,
}

impl From<ConstructAuditReportDto> for McpAuditReportWire {
    fn from(r: ConstructAuditReportDto) -> Self {
        Self {
            status: r.status,
            error_count: r.error_count,
            warning_count: r.warning_count,
            info_count: r.info_count,
            skipped_count: r.skipped_count,
            pass_count: r.pass_count,
            intent: r.intent,
            novelty_status: r.novelty_status,
            paired_species_count: r.paired_species_count,
            operon_pair_count: r.operon_pair_count,
            compartment_conflict: r.compartment_conflict,
            compartment_summary: r.compartment_summary,
            cofactor_summary: r.cofactor_summary,
            shared_pdb_assemblies: r.shared_pdb_assemblies,
            diagnostics: r.diagnostics,
            chains: r
                .chains
                .into_iter()
                .map(McpChainViabilityWire::from)
                .collect(),
            epistasis_gating_mode: r.epistasis_gating_mode,
            epistasis: r.epistasis,
            batch_leaderboard: r.batch_leaderboard,
            dms_window: r.dms_window,
        }
    }
}

fn truncate_utf8_chars(s: &mut String, max_chars: usize) {
    if let Some((byte_idx, _)) = s.char_indices().nth(max_chars) {
        let prefix = &s[..byte_idx];
        let min_word_cut = byte_idx / 2;
        let clean_cut = prefix
            .rfind([' ', ',', ';'])
            .filter(|&idx| idx >= min_word_cut)
            .unwrap_or(byte_idx);
        s.truncate(clean_cut);
        let trimmed_len = s.trim_end_matches([' ', ',', ';']).len();
        s.truncate(trimmed_len);
        s.push_str("...");
    }
}

fn fits_mcp_frame_budget(
    resp: &McpEvaluateConstructResponse,
    req_id: &Value,
) -> anyhow::Result<bool> {
    let val = serde_json::to_value(resp)?;
    let single = ToolEnvelopeMode::TextContentOnly.wrap_tool_payload(req_id.clone(), &val)?;
    let single_len = serde_json::to_string(&single)?.len();
    Ok(single_len < MAX_MCP_RESPONSE_BYTES)
}

pub(super) fn compact_evaluate_construct_for_id(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
) -> anyhow::Result<Value> {
    // Stage 0: Strip multi-hundred-byte inline variant/ortholog sequences and cap pathological headers.
    for ch in &mut resp.report.chains {
        truncate_utf8_chars(&mut ch.header, 80);
        for v in &mut ch.recommended_variants {
            v.sequence.clear();
            v.fasta_snippet.clear();
        }
        for orth in &mut ch.backup_orthologs {
            orth.sequence.clear();
        }
    }
    for d in &mut resp.report.diagnostics {
        if let Some(ref mut hdr) = d.chain_header {
            truncate_utf8_chars(hdr, 80);
        }
    }
    if fits_mcp_frame_budget(resp, req_id)? {
        return Ok(serde_json::to_value(&*resp)?);
    }

    resp.preview_truncated = true;
    apply_stage1_construct_compaction(&mut resp.report);
    if fits_mcp_frame_budget(resp, req_id)? {
        return Ok(serde_json::to_value(&*resp)?);
    }

    apply_stage2_construct_compaction(resp);
    if fits_mcp_frame_budget(resp, req_id)? {
        return Ok(serde_json::to_value(&*resp)?);
    }

    apply_stage3_construct_compaction(&mut resp.report);
    if fits_mcp_frame_budget(resp, req_id)? {
        return Ok(serde_json::to_value(&*resp)?);
    }

    apply_stage4_multimer_compaction(resp, req_id)
}

fn apply_stage1_construct_compaction(report: &mut McpAuditReportWire) {
    let is_single_chain = report.chains.len() <= 1;
    report
        .diagnostics
        .retain(|d| d.severity != ConstructDiagnosticSeverity::Pass);
    report.diagnostics.truncate(12);
    for d in &mut report.diagnostics {
        d.remediation = None;
        if is_single_chain {
            d.chain_header = None;
        }
        truncate_utf8_chars(&mut d.message, 96);
    }
    truncate_utf8_chars(&mut report.compartment_summary, 96);
    report.shared_pdb_assemblies.truncate(2);
    if let Some(ref mut ep) = report.epistasis {
        ep.top_couplings.truncate(3);
    }
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(4);
    }
    if let Some(ref mut dms) = report.dms_window {
        dms.top_single_mutants.truncate(3);
        dms.top_double_mutants.truncate(2);
    }
    for ch in &mut report.chains {
        ch.recommended_variants.clear();
        ch.backup_orthologs.truncate(1);
        ch.violations.truncate(4);
        ch.inter_domain_linkers.truncate(2);
        ch.chemical_liabilities.truncate(2);
        ch.liability_motifs.truncate(2);
        ch.compartment_hints.truncate(2);
        ch.cofactor_hints.truncate(2);
        if let Some(ref mut crop) = ch.soluble_core_crop {
            crop.topology_spans.clear();
            crop.rationale.clear();
        }
        if let Some(ref mut cp) = ch.cleavage_profile {
            cp.mature_n_degron = None;
        }
        if let Some(ref mut cap) = ch.boundary_cap_audit {
            cap.boundary_note = None;
        }
        if let Some(ref mut surf) = ch.surface_audit {
            surf.surface_aggregation_patches.truncate(1);
            surf.exposed_free_cysteines.truncate(2);
            surf.disulfide_pairs.truncate(1);
            surf.electrostatic_patches.truncate(1);
        }
        if let Some(ref mut rescue) = ch.construct_rescue {
            rescue.n_degron_audit.recommendation.clear();
            rescue.pross_rescue_mutations.truncate(2);
            rescue.serp_patches.truncate(1);
            rescue.rescue_note = None;
        }
    }
}

fn apply_stage2_construct_compaction(resp: &mut McpEvaluateConstructResponse) {
    if resp.exported_path.is_some() {
        resp.output_path = None;
    }
    let report = &mut resp.report;
    report.diagnostics.retain(|d| {
        matches!(
            d.severity,
            ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
        ) || d.code == "CLADE_CONSERVATION_SKIPPED"
    });
    report.diagnostics.truncate(8);
    truncate_utf8_chars(&mut report.compartment_summary, 64);
    report.cofactor_summary.truncate(2);
    report.shared_pdb_assemblies.clear();
    if let Some(ref mut ep) = report.epistasis {
        ep.top_couplings.truncate(2);
    }
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(2);
    }
    if let Some(ref mut dms) = report.dms_window {
        dms.top_single_mutants.truncate(2);
        dms.top_double_mutants.truncate(1);
    }
    let is_single_chain = report.chains.len() <= 1;
    for ch in &mut report.chains {
        ch.backup_orthologs.clear();
        ch.violations.truncate(3);
        ch.inter_domain_linkers.truncate(2);
        ch.chemical_liabilities.clear();
        ch.liability_motifs.clear();
        ch.compartment_hints.truncate(1);
        ch.cofactor_hints.truncate(1);
        if !is_single_chain {
            ch.cleavage_profile = None;
        }
        ch.buffer_audit = None;
        ch.boundary_cap_audit = None;
        ch.surface_audit = None;
        if let Some(ref mut rescue) = ch.construct_rescue {
            rescue.pross_rescue_mutations.clear();
            rescue.serp_patches.clear();
            rescue.rescue_note = None;
        }
    }
}

fn apply_stage3_construct_compaction(report: &mut McpAuditReportWire) {
    let has_suite = report.batch_leaderboard.is_some() || report.dms_window.is_some();
    report.diagnostics.truncate(if has_suite { 1 } else { 4 });
    for d in &mut report.diagnostics {
        truncate_utf8_chars(&mut d.message, 80);
    }
    report.cofactor_summary.clear();
    truncate_utf8_chars(&mut report.compartment_summary, 48);
    if let Some(ref mut ep) = report.epistasis {
        ep.top_couplings.truncate(1);
    }
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(1);
    }
    if let Some(ref mut dms) = report.dms_window {
        dms.top_single_mutants.truncate(1);
        dms.top_double_mutants.truncate(1);
    }
    for ch in &mut report.chains {
        ch.cleavage_profile = None;
        ch.violations.clear();
        ch.inter_domain_linkers.clear();
        ch.compartment_hints.clear();
        ch.cofactor_hints.clear();
        if has_suite {
            ch.construct_fitness = None;
            ch.soluble_core_crop = None;
        }
    }
}

fn apply_stage4_multimer_compaction(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
) -> anyhow::Result<Value> {
    resp.report.diagnostics.truncate(2);
    for ch in &mut resp.report.chains {
        ch.construct_rescue = None;
        ch.soluble_core_crop = None;
    }
    if fits_mcp_frame_budget(resp, req_id)? {
        return Ok(serde_json::to_value(&*resp)?);
    }
    resp.chain_count = Some(resp.report.chains.len());
    resp.report.chains.sort_by_key(|ch| {
        let rank = match ch.status {
            ConstructPreFlightStatus::Error => 0u8,
            ConstructPreFlightStatus::Warning => 1u8,
            ConstructPreFlightStatus::Pass => 2u8,
        };
        (rank, ch.chain_index)
    });
    for max_chains in [2usize, 1, 0] {
        if resp.report.chains.len() > max_chains {
            resp.report.chains.truncate(max_chains);
        }
        if max_chains == 0 {
            resp.report.diagnostics.clear();
        }
        if fits_mcp_frame_budget(resp, req_id)? {
            return Ok(serde_json::to_value(&*resp)?);
        }
    }
    Ok(serde_json::to_value(&*resp)?)
}
