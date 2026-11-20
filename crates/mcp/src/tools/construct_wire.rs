//! Typed MCP Wire Envelope and Deterministic `< 16,384 B` (`INV-5.1`) Compaction
//! for `pvault_evaluate_construct` (`pvault_mcp::tools::construct_wire`).

use crate::compaction::{MAX_MCP_RESPONSE_BYTES, ToolEnvelopeMode};
use pvault_audit::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditReportDto, ConstructColumnViolationDto,
    ConstructDiagnosticItemDto, ConstructDomainSpanDto, ConstructNoveltyStatus,
    ConstructTemplateMutationDto, OrthologBackupDto, SharedPdbAssemblyDto,
    SynthesizedConstructVariantDto,
};
use pvault_core::biophysics::{
    ChemicalDegradationSiteDto, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, NDegronAuditDto, SolubleCoreCropDto, TerminalBoundaryCapAuditDto,
};
use pvault_query::reader::{
    ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary, EpistasisGatingMode,
    WindowedDmsReport,
};
use pvault_query::service::ConstructRescueReportDto;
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

/// Typed wire mirror of [`CleavageMatureProfileDto`] allowing Stage 1/2 inline omission of
/// duplicate `mature_n_degron` under `< 16,384 B` (`INV-5.1`) compaction.
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpCleavageProfileWire {
    pub(super) detected_tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) protease_site: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cleavage_pos: Option<pvault_core::types::ConstructPos1>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) c_cleavage_pos: Option<pvault_core::types::ConstructPos1>,
    pub(super) mature_span: Option<pvault_core::types::ConstructSpan1>,
    pub(super) target_core_span: Option<pvault_core::types::ConstructSpan1>,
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
            cleavage_pos: p.cleavage_pos,
            c_cleavage_pos: p.c_cleavage_pos,
            mature_span: p.mature_span,
            target_core_span: p.target_core_span,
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

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&T) -> bool signature"
)]
const fn is_zero_u16(val: &u16) -> bool {
    *val == 0
}

/// Typed wire mirror of [`IsoelectricBufferAuditDto`] whose Stage 0–1 serialization is 100%
/// identical to [`IsoelectricBufferAuditDto`], while allowing Stage 2 to strip only the 17-point
/// titration array (`charge_curve_ph55_95`) and preserve all scalar Good's alkanesulfonate buffer
/// fields (`charge_epps_ph85`, `non_titratable_cys_masked`, crash-checked escape buffers).
#[derive(Copy, Clone, Debug, PartialEq, Serialize)]
pub(super) struct McpBufferAuditWire {
    pub(super) in_precipitation_zone: bool,
    pub(super) active_pi: f32,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub(super) non_titratable_cys_masked: u16,
    pub(super) net_charge_ph74: f32,
    pub(super) charge_mes_ph60: f32,
    pub(super) charge_epps_ph85: f32,
    pub(super) n_to_c_charge_dipole_1d: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_acidic_buffer: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_acidic_charge: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_basic_buffer: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_basic_charge: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) charge_curve_ph55_95: Option<[f32; 17]>,
}

impl McpBufferAuditWire {
    #[inline]
    pub(super) fn strip_titration_curves(&mut self) {
        self.charge_curve_ph55_95 = None;
    }
}

impl From<IsoelectricBufferAuditDto> for McpBufferAuditWire {
    fn from(b: IsoelectricBufferAuditDto) -> Self {
        Self {
            in_precipitation_zone: b.in_precipitation_zone,
            active_pi: b.active_pi,
            non_titratable_cys_masked: b.non_titratable_cys_masked,
            net_charge_ph74: b.net_charge_ph74,
            charge_mes_ph60: b.charge_mes_ph60,
            charge_epps_ph85: b.charge_epps_ph85,
            n_to_c_charge_dipole_1d: b.n_to_c_charge_dipole_1d,
            recommended_acidic_buffer: b.recommended_acidic_buffer,
            recommended_acidic_charge: b.recommended_acidic_charge,
            recommended_basic_buffer: b.recommended_basic_buffer,
            recommended_basic_charge: b.recommended_basic_charge,
            charge_curve_ph55_95: Some(b.charge_curve_ph55_95),
        }
    }
}

/// Typed wire mirror of [`ChainViabilityDto`] whose Stage 0 serialization is 100% identical to
/// [`ChainViabilityDto`] (aside from stripped inline variant/ortholog sequences) while supporting
/// typed Stage 1–4 progressive bounding (`INV-5.1`).
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpChainViabilityWire {
    pub(super) chain_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) identical_to_chain_id: Option<u32>,
    pub(super) header: String,
    pub(super) seq_len: usize,
    pub(super) matched_accession: Option<String>,
    pub(super) matched_seq_id: Option<u32>,
    pub(super) cluster_id: Option<u32>,
    pub(super) family_name: Option<String>,
    pub(super) neff: f32,
    pub(super) homolog_count: usize,
    pub(super) has_signal_peptide: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) signal_peptide_provenance: Option<pvault_core::biophysics::SignalPeptideProvenance>,
    pub(super) signal_peptide_cleavage_pos: Option<pvault_core::types::ConstructPos1>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) cofactors: Vec<pvault_audit::CofactorAnnotationDto>,
    pub(super) backup_orthologs: Vec<OrthologBackupDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cleavage_profile: Option<McpCleavageProfileWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) buffer_audit: Option<McpBufferAuditWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cropped_buffer_audit: Option<McpBufferAuditWire>,
    pub(super) chemical_liabilities: Vec<ChemicalDegradationSiteDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) boundary_cap_audit: Option<TerminalBoundaryCapAuditDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) soluble_core_crop: Option<SolubleCoreCropDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) domains: Vec<ConstructDomainSpanDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) template_mutations: Vec<ConstructTemplateMutationDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) putative_nglyc_positions: Vec<pvault_core::types::ConstructPos1>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) epistasis_gating_mode: Option<EpistasisGatingMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) epistasis: Option<ColumnEpistasisReport>,
}

impl From<ChainViabilityDto> for McpChainViabilityWire {
    fn from(c: ChainViabilityDto) -> Self {
        Self {
            chain_id: c.chain_id,
            identical_to_chain_id: c.identical_to_chain_id,
            header: c.header,
            seq_len: c.seq_len,
            matched_accession: c.matched_accession,
            matched_seq_id: c.matched_seq_id,
            cluster_id: c.cluster_id,
            family_name: c.family_name,
            neff: c.neff,
            homolog_count: c.homolog_count,
            has_signal_peptide: c.has_signal_peptide,
            signal_peptide_provenance: c.signal_peptide_provenance,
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
            cofactors: c.cofactors,
            backup_orthologs: c.backup_orthologs,
            cleavage_profile: Some(McpCleavageProfileWire::from(c.cleavage_profile)),
            buffer_audit: Some(McpBufferAuditWire::from(c.buffer_audit)),
            cropped_buffer_audit: c.cropped_buffer_audit.map(McpBufferAuditWire::from),
            chemical_liabilities: c.chemical_liabilities,
            boundary_cap_audit: Some(c.boundary_cap_audit),
            soluble_core_crop: Some(c.soluble_core_crop),
            domains: c.domains,
            template_mutations: c.template_mutations,
            putative_nglyc_positions: c.putative_nglyc_positions,
            inter_domain_linkers: c.inter_domain_linkers,
            recommended_variants: c.recommended_variants,
            violations: c.violations,
            construct_fitness: c.construct_fitness,
            surface_audit: c.surface_audit,
            construct_rescue: c.construct_rescue,
            epistasis_gating_mode: c.epistasis_gating_mode,
            epistasis: c.epistasis,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) cofactors: Vec<pvault_audit::CofactorAnnotationDto>,
    pub(super) shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub(super) diagnostics: Vec<ConstructDiagnosticItemDto>,
    pub(super) chains: Vec<McpChainViabilityWire>,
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
            cofactors: r.cofactors,
            shared_pdb_assemblies: r.shared_pdb_assemblies,
            diagnostics: r.diagnostics,
            chains: r
                .chains
                .into_iter()
                .map(McpChainViabilityWire::from)
                .collect(),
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

fn to_normalized_construct_value(resp: &McpEvaluateConstructResponse) -> anyhow::Result<Value> {
    let mut val = serde_json::to_value(resp)?;
    crate::compaction::normalize_mcp_json_floats(&mut val);
    Ok(val)
}

fn try_fit_normalized_construct_value(
    resp: &McpEvaluateConstructResponse,
    req_id: &Value,
    max_bytes: usize,
) -> anyhow::Result<Option<Value>> {
    let val = to_normalized_construct_value(resp)?;
    let single = ToolEnvelopeMode::TextContentOnly.wrap_tool_payload(req_id.clone(), &val)?;
    let single_len = serde_json::to_string(&single)?.len();
    Ok((single_len < max_bytes).then_some(val))
}

pub(super) fn compact_evaluate_construct_for_id(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
) -> anyhow::Result<Value> {
    compact_evaluate_construct_with_limit(resp, req_id, MAX_MCP_RESPONSE_BYTES)
}

fn compact_evaluate_construct_with_limit(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
    max_bytes: usize,
) -> anyhow::Result<Value> {
    // Stage 0: Strip multi-hundred-byte inline variant/ortholog sequences and cap pathological headers;
    // retain full untruncated chains, buffer_audit + cropped_buffer_audit ([f32; 17] curves), surface_audit,
    // removed_functional_motifs, and epistasis (`preview_truncated = false`).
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
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    resp.preview_truncated = true;
    apply_stage1_construct_compaction(&mut resp.report);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage2_construct_compaction(resp);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage3_construct_compaction(&mut resp.report);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage4_multimer_compaction(resp, req_id, max_bytes)
}

fn apply_stage1_construct_compaction(report: &mut McpAuditReportWire) {
    let is_single_chain = report.chains.len() <= 1;
    report
        .diagnostics
        .retain(|d| d.severity != ConstructDiagnosticSeverity::Pass);
    report
        .diagnostics
        .truncate(if is_single_chain { 16 } else { 12 });
    for d in &mut report.diagnostics {
        d.remediation = None;
        if is_single_chain {
            d.chain_header = None;
        } else if let Some(ref mut hdr) = d.chain_header {
            truncate_utf8_chars(hdr, 36);
        }
        truncate_utf8_chars(&mut d.message, if is_single_chain { 120 } else { 96 });
    }
    truncate_utf8_chars(&mut report.compartment_summary, 96);
    report.shared_pdb_assemblies.truncate(4);
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(8);
    }
    if let Some(ref mut dms) = report.dms_window {
        dms.top_single_mutants.truncate(6);
        dms.top_double_mutants.truncate(4);
    }
    for ch in &mut report.chains {
        if !is_single_chain {
            truncate_utf8_chars(&mut ch.header, 48);
        }
        if ch.identical_to_chain_id.is_some() {
            compact_duplicate_chain_stage1(ch);
            continue;
        }
        if let Some(ref mut ep) = ch.epistasis {
            ep.top_couplings.truncate(8);
        }
        ch.recommended_variants
            .truncate(if is_single_chain { 2 } else { 1 });
        if is_single_chain {
            ch.backup_orthologs.truncate(1);
        } else {
            ch.backup_orthologs.clear();
        }
        ch.violations.truncate(if is_single_chain { 4 } else { 2 });
        ch.inter_domain_linkers
            .truncate(if is_single_chain { 2 } else { 1 });
        ch.domains.truncate(if is_single_chain { 4 } else { 2 });
        ch.template_mutations
            .truncate(if is_single_chain { 4 } else { 2 });
        ch.putative_nglyc_positions
            .truncate(if is_single_chain { 8 } else { 4 });
        ch.chemical_liabilities
            .truncate(if is_single_chain { 4 } else { 2 });
        ch.liability_motifs
            .truncate(if is_single_chain { 4 } else { 2 });
        ch.compartment_hints.truncate(2);
        ch.cofactor_hints.truncate(2);
        ch.cofactors.truncate(2);
        if let Some(ref mut crop) = ch.soluble_core_crop {
            crop.topology_spans.clear();
            crop.rationale.clear();
            // Retain `crop.removed_functional_motifs` across Stages 0..=2.
        }
        if is_single_chain {
            if let Some(ref mut cp) = ch.cleavage_profile {
                cp.mature_n_degron = None;
            }
            if let Some(ref mut cap) = ch.boundary_cap_audit {
                cap.boundary_note = None;
            }
        } else {
            ch.cleavage_profile = None;
            ch.boundary_cap_audit = None;
        }
        if let Some(ref mut surf) = ch.surface_audit {
            surf.disulfide_pairs_total_count = surf
                .disulfide_pairs_total_count
                .max(u16::try_from(surf.disulfide_pairs.len()).unwrap_or(u16::MAX));
            let cap = if is_single_chain { 2 } else { 1 };
            surf.exposed_free_cysteines.truncate(cap);
            surf.disulfide_pairs.truncate(cap);
        }
        if let Some(ref mut rescue) = ch.construct_rescue {
            rescue.n_degron_audit.recommendation.clear();
            rescue
                .pross_rescue_mutations
                .truncate(if is_single_chain { 2 } else { 1 });
            rescue.serp_patches.truncate(1);
            rescue.rescue_note = None;
        }
    }
}

fn compact_duplicate_chain_stage1(ch: &mut McpChainViabilityWire) {
    ch.epistasis = None;
    ch.construct_fitness = None;
    ch.recommended_variants.clear();
    ch.backup_orthologs.clear();
    ch.violations.clear();
    ch.inter_domain_linkers.clear();
    ch.domains.clear();
    ch.template_mutations.clear();
    ch.putative_nglyc_positions.clear();
    ch.chemical_liabilities.clear();
    ch.liability_motifs.clear();
    ch.compartment_hints.clear();
    ch.cofactor_hints.clear();
    ch.cofactors.clear();
    ch.cleavage_profile = None;
    ch.buffer_audit = None;
    ch.cropped_buffer_audit = None;
    ch.boundary_cap_audit = None;
    ch.soluble_core_crop = None;
    ch.construct_rescue = None;
    if let Some(ref mut surf) = ch.surface_audit {
        surf.disulfide_pairs_total_count = surf
            .disulfide_pairs_total_count
            .max(u16::try_from(surf.disulfide_pairs.len()).unwrap_or(u16::MAX));
        surf.exposed_free_cysteines.truncate(1);
        surf.disulfide_pairs.truncate(1);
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
    report.cofactors.truncate(2);
    report.shared_pdb_assemblies.truncate(2);
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(4);
    }
    if let Some(ref mut dms) = report.dms_window {
        dms.top_single_mutants.truncate(3);
        dms.top_double_mutants.truncate(2);
    }
    let is_single_chain = report.chains.len() <= 1;
    for ch in &mut report.chains {
        if let Some(ref mut ep) = ch.epistasis {
            ep.top_couplings.clear();
        }
        ch.recommended_variants.clear();
        ch.backup_orthologs.clear();
        ch.violations.truncate(3);
        ch.inter_domain_linkers.truncate(2);
        ch.domains.truncate(2);
        ch.template_mutations.truncate(2);
        ch.putative_nglyc_positions.truncate(4);
        ch.chemical_liabilities.clear();
        ch.liability_motifs.clear();
        ch.compartment_hints.truncate(1);
        ch.cofactor_hints.truncate(1);
        ch.cofactors.truncate(1);
        if !is_single_chain {
            ch.cleavage_profile = None;
        }
        if let Some(ref mut buf) = ch.buffer_audit {
            buf.strip_titration_curves();
        }
        if let Some(ref mut cbuf) = ch.cropped_buffer_audit {
            cbuf.strip_titration_curves();
        }
        ch.boundary_cap_audit = None;
        if let Some(ref mut surf) = ch.surface_audit {
            surf.disulfide_pairs_total_count = surf
                .disulfide_pairs_total_count
                .max(u16::try_from(surf.disulfide_pairs.len()).unwrap_or(u16::MAX));
            surf.exposed_free_cysteines.clear();
            surf.disulfide_pairs.clear();
        }
        if let Some(ref mut rescue) = ch.construct_rescue {
            rescue.pross_rescue_mutations.clear();
            rescue.serp_patches.clear();
            rescue.rescue_note = None;
        }
    }
}

fn apply_stage3_construct_compaction(report: &mut McpAuditReportWire) {
    let has_suite = report.batch_leaderboard.is_some() || report.dms_window.is_some();
    report.diagnostics.truncate(if has_suite { 2 } else { 4 });
    for d in &mut report.diagnostics {
        truncate_utf8_chars(&mut d.message, 80);
    }
    report.cofactor_summary.clear();
    report.cofactors.clear();
    report.shared_pdb_assemblies.clear();
    truncate_utf8_chars(&mut report.compartment_summary, 48);
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(2);
    }
    if let Some(ref mut dms) = report.dms_window {
        dms.top_single_mutants.truncate(1);
        dms.top_double_mutants.truncate(1);
    }
    for ch in &mut report.chains {
        if let Some(ref mut ep) = ch.epistasis {
            ep.top_couplings.clear();
        }
        ch.cleavage_profile = None;
        ch.cropped_buffer_audit = None;
        ch.surface_audit = None;
        ch.construct_rescue = None;
        ch.recommended_variants.clear();
        ch.violations.clear();
        ch.inter_domain_linkers.clear();
        ch.domains.clear();
        ch.template_mutations.clear();
        ch.putative_nglyc_positions.clear();
        ch.compartment_hints.clear();
        ch.cofactor_hints.clear();
        ch.cofactors.clear();
        if let Some(ref mut crop) = ch.soluble_core_crop {
            crop.removed_functional_motifs.clear();
        }
        if has_suite {
            ch.construct_fitness = None;
            ch.soluble_core_crop = None;
        }
    }
}

fn apply_stage4_multimer_compaction(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
    max_bytes: usize,
) -> anyhow::Result<Value> {
    resp.report.diagnostics.truncate(2);
    for ch in &mut resp.report.chains {
        ch.buffer_audit = None;
        ch.construct_rescue = None;
        ch.soluble_core_crop = None;
    }
    if let Some(val) =
        try_fit_normalized_construct_value(resp, req_id, max_bytes.min(MAX_MCP_RESPONSE_BYTES))?
    {
        return Ok(val);
    }
    resp.chain_count = Some(resp.report.chains.len());
    let preserve_chain_1_epistasis = resp
        .report
        .chains
        .first()
        .is_some_and(|c| c.epistasis.is_some());
    resp.report.chains.sort_by_key(|ch| {
        let pin_first = u8::from(!(preserve_chain_1_epistasis && ch.chain_id == 1));
        let is_duplicate = u8::from(ch.identical_to_chain_id.is_some());
        let rank = match ch.status {
            ConstructPreFlightStatus::Error => 0u8,
            ConstructPreFlightStatus::Warning => 1u8,
            ConstructPreFlightStatus::Pass => 2u8,
        };
        (pin_first, is_duplicate, rank, ch.chain_id)
    });
    for max_chains in [4usize, 2, 1, 0] {
        if resp.report.chains.len() > max_chains {
            resp.report.chains.truncate(max_chains);
        }
        if max_chains == 0 {
            resp.report.diagnostics.clear();
        }
        if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
            return Ok(val);
        }
    }
    to_normalized_construct_value(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::{
        RemovedFunctionalMotifDto, compute_soluble_core_crop, evaluate_cleavage_and_mature_profile,
        evaluate_isoelectric_buffer_audit, evaluate_terminal_boundary_caps,
    };
    use pvault_core::types::Residue;
    use serde_json::json;

    fn make_stage2_test_report() -> ConstructAuditReportDto {
        let seq: Vec<Residue> = "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let poly = pvault_core::types::PolypeptideSlice::full_length(&seq);
        let mut crop = compute_soluble_core_crop(poly);
        crop.crop_applied = true;
        crop.recommended_span = pvault_core::types::ConstructSpan1::from_raw_1based(16, 60);
        crop.removed_functional_motifs
            .push(RemovedFunctionalMotifDto {
                motif_id: "myristoylation_n_gly".to_owned(),
                name: "N-myristoylation".to_owned(),
                span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 6).expect("1..=6"),
            });
        let chain = ChainViabilityDto {
            chain_id: 1,
            identical_to_chain_id: None,
            header: "Q9SCY5".to_owned(),
            seq_len: seq.len(),
            matched_accession: Some("Q9SCY5".to_owned()),
            matched_seq_id: Some(0),
            cluster_id: Some(0),
            family_name: None,
            neff: 32.0,
            homolog_count: 40,
            has_signal_peptide: false,
            signal_peptide_provenance: Some(
                pvault_core::biophysics::SignalPeptideProvenance::Predicted,
            ),
            signal_peptide_cleavage_pos: None,
            tm_helices: 0,
            coiled_coils: 0,
            longest_idr: 30,
            max_hydro_19: 0.4,
            gravy: -0.6,
            cys_count: 1,
            aliphatic_index: 65.0,
            net_charge_ph74: -6.0,
            status: ConstructPreFlightStatus::Warning,
            liability_motifs: Vec::new(),
            compartment_hints: Vec::new(),
            cofactor_hints: Vec::new(),
            cofactors: Vec::new(),
            backup_orthologs: Vec::new(),
            cleavage_profile: evaluate_cleavage_and_mature_profile(
                poly,
                ConstructCompartmentIntent::Cytosolic,
            ),
            buffer_audit: evaluate_isoelectric_buffer_audit(&seq),
            cropped_buffer_audit: Some(evaluate_isoelectric_buffer_audit(&seq[15..])),
            chemical_liabilities: Vec::new(),
            boundary_cap_audit: evaluate_terminal_boundary_caps(poly, 1, 60),
            soluble_core_crop: crop,
            domains: Vec::new(),
            template_mutations: Vec::new(),
            putative_nglyc_positions: Vec::new(),
            inter_domain_linkers: Vec::new(),
            recommended_variants: Vec::new(),
            violations: Vec::new(),
            construct_fitness: None,
            surface_audit: Some(ChainSurfaceAuditDto::default()),
            construct_rescue: None,
            epistasis_gating_mode: Some(EpistasisGatingMode::Contact3dGated),
            epistasis: Some(ColumnEpistasisReport {
                cluster_id: pvault_core::types::ClusterId::new(1).unwrap(),
                evaluated_seqs: 40,
                active_columns: 12,
                top_couplings: Vec::new(),
            }),
        };
        ConstructAuditReportDto {
            vault: None,
            status: ConstructPreFlightStatus::Warning,
            error_count: 0,
            warning_count: 1,
            info_count: 0,
            skipped_count: 0,
            pass_count: 0,
            intent: ConstructCompartmentIntent::Cytosolic,
            novelty_status: ConstructNoveltyStatus::None,
            paired_species_count: 0,
            operon_pair_count: 0,
            compartment_conflict: false,
            compartment_summary: "Cytosolic".to_owned(),
            cofactor_summary: Vec::new(),
            cofactors: Vec::new(),
            shared_pdb_assemblies: Vec::new(),
            diagnostics: Vec::new(),
            chains: vec![chain],
            batch_leaderboard: None,
            dms_window: None,
        }
    }

    #[test]
    fn stage2_strips_curves_while_retaining_scalar_cropped_buffer_and_motifs_until_stage3() {
        let report = make_stage2_test_report();

        let mut resp =
            McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), report);
        let stage0_val = compact_evaluate_construct_for_id(&mut resp.clone(), &json!(1)).unwrap();
        assert_eq!(
            stage0_val["chains"][0]["buffer_audit"]["charge_curve_ph55_95"]
                .as_array()
                .map(Vec::len),
            Some(17)
        );
        assert_eq!(
            stage0_val["chains"][0]["cropped_buffer_audit"]["charge_curve_ph55_95"]
                .as_array()
                .map(Vec::len),
            Some(17)
        );
        assert!(stage0_val["chains"][0]["buffer_audit"]["charge_epps_ph85"].is_number());

        apply_stage1_construct_compaction(&mut resp.report);
        apply_stage2_construct_compaction(&mut resp);
        let stage2_val = serde_json::to_value(&resp).unwrap();
        assert!(
            stage2_val["chains"][0]["buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none()
        );
        assert!(
            stage2_val["chains"][0]["cropped_buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none()
        );
        assert!(stage2_val["chains"][0]["cropped_buffer_audit"]["charge_epps_ph85"].is_number());
        assert_eq!(
            stage2_val["chains"][0]["soluble_core_crop"]["removed_functional_motifs"]
                .as_array()
                .map(Vec::len),
            Some(1)
        );

        apply_stage3_construct_compaction(&mut resp.report);
        let stage3_val = serde_json::to_value(&resp).unwrap();
        assert!(
            stage3_val["chains"][0]
                .get("cropped_buffer_audit")
                .is_none()
        );
        assert!(
            stage3_val["chains"][0]["soluble_core_crop"]
                .get("removed_functional_motifs")
                .is_none()
        );
        assert!(
            stage3_val["chains"][0]["epistasis"].is_object(),
            "Stage 3 compaction must retain scalar chains[0].epistasis summary"
        );
    }

    #[test]
    fn homomer_alpha6_compaction_preserves_identical_to_chain_id_and_fits_16kib_budget() {
        let mut report = make_stage2_test_report();
        let rep = report.chains[0].clone();
        for copy_id in 2..=6u32 {
            let mut dup = rep.clone();
            dup.chain_id = copy_id;
            dup.header = format!("Q9SCY5_copy{copy_id}");
            dup.identical_to_chain_id = Some(1);
            report.chains.push(dup);
        }
        let mut resp =
            McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), report);
        let payload = compact_evaluate_construct_for_id(&mut resp, &json!(42))
            .expect("alpha_6 MCP compaction succeeds");
        let wrapped = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(42), &payload)
            .expect("wrap payload");
        let wire_bytes = serde_json::to_string(&wrapped)
            .expect("serialize MCP frame")
            .len();
        assert!(
            wire_bytes < MAX_MCP_RESPONSE_BYTES,
            "alpha_6 MCP frame must stay strictly below INV-5.1 ceiling (16384 B), got {wire_bytes}"
        );
        let chains = payload["chains"].as_array().expect("chains array");
        assert_eq!(
            chains.len(),
            6,
            "Stage 1 duplicate compaction must keep all 6 homomer chains"
        );
        assert!(chains[0].get("identical_to_chain_id").is_none());
        for (idx, ch) in chains.iter().enumerate().skip(1) {
            assert_eq!(
                ch["identical_to_chain_id"].as_u64(),
                Some(1),
                "Chain #{} must serialize identical_to_chain_id == 1",
                idx + 1
            );
            assert_eq!(ch["status"].as_str(), Some("warning"));
        }
    }
}
