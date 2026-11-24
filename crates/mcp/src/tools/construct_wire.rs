//! Typed MCP Wire Envelope and Deterministic `< 16,384 B` (`INV-5.1`) Compaction
//! for `pvault_evaluate_construct` (`pvault_mcp::tools::construct_wire`).

use crate::compaction::{MAX_MCP_RESPONSE_BYTES, ToolEnvelopeMode};
use pvault_audit::{
    AuditDiagnosticCode, ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditReportDto,
    ConstructColumnViolationDto, ConstructDiagnosticItemDto, ConstructDomainSpanDto,
    ConstructNoveltyStatus, ConstructTemplateMutationDto, OrthologBackupDto, PdbSubunitMappingDto,
    SharedPdbAssemblyDto, SynthesizedConstructVariantDto, VariantMutationDto,
};
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, DetectedTerminalTagDto,
    HostNDegronOutcomeDto, InterDomainLinkerAuditDto, IsoelectricBufferAuditDto,
    MapExcisionOutcome, NDegronAuditDto, SolubleCoreCropDto, TerminalBoundaryCapAuditDto,
};
use pvault_query::reader::{
    ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary, EpistasisGatingMode,
    WindowedDmsReport,
};
use pvault_query::service::ConstructRescueReportDto;
#[cfg(test)]
use pvault_query::service::ProssRescueMutationDto;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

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
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) dms_double_mutants_truncated: bool,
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
            dms_double_mutants_truncated: false,
            report: McpAuditReportWire::from(report),
        }
    }

    pub(super) fn truncate_dms_for_inline(&mut self, inline_top_k: usize) {
        self.truncate_dms_entries(inline_top_k, inline_top_k);
    }

    /// Returns `true` iff Stage-0 wire hygiene will strip any variant `sequence`/`fasta_snippet`,
    /// `backup_ortholog` `sequence`, or truncate any chain/diagnostic header (`> 80` chars)
    /// (`INV-P0-4-REMOTE-MCP-DOWNLOAD-URL`).
    #[must_use]
    pub(super) fn has_stage0_strippable_payload(&self) -> bool {
        let chain_stripped = self.report.chains.iter().any(|ch| {
            ch.header.chars().count() > 80
                || ch
                    .recommended_variants
                    .iter()
                    .any(|v| v.sequence.is_some() || v.fasta_snippet.is_some())
                || ch.backup_orthologs.iter().any(|o| o.sequence.is_some())
        });
        if chain_stripped {
            return true;
        }
        self.report
            .diagnostics
            .iter()
            .chain(self.report.post_crop_diagnostics.iter())
            .any(|d| {
                d.chain_header
                    .as_deref()
                    .is_some_and(|h| h.chars().count() > 80)
            })
    }

    /// Strips the 17-point titration curve arrays (`charge_curve_ph55_95`) on all chains for
    /// inline MCP wire responses (`INV-LANE1C-WIRE-DIET-3`).
    pub(super) fn strip_titration_curves(&mut self) {
        for ch in &mut self.report.chains {
            if let Some(ref mut buf) = ch.buffer_audit {
                buf.strip_titration_curves();
            }
            if let Some(ref mut cbuf) = ch.cropped_buffer_audit {
                cbuf.strip_titration_curves();
            }
        }
    }

    /// Attempts to fit the response within `MAX_MCP_RESPONSE_BYTES` (`< 16,384 B`) after applying
    /// the Stage-0 titration curve diet (`INV-LANE1C-WIRE-DIET-3`).
    ///
    /// Used on remote HTTP MCP when `output_path` is omitted and `has_stage0_strippable_payload()`
    /// is false so small uncompacted responses incur zero artifact sink overhead (`INV-P0-4-REMOTE-MCP-DOWNLOAD-URL`)
    /// while oversized responses restore the 17-point curves intact before sinking the full export.
    pub(super) fn try_fit_stage0_diet_for_id(
        &mut self,
        req_id: &Value,
    ) -> anyhow::Result<Option<Value>> {
        struct SavedChainCurves {
            raw: Option<[f32; 17]>,
            cropped: Option<[f32; 17]>,
        }

        let saved_curves: Vec<SavedChainCurves> = self
            .report
            .chains
            .iter()
            .map(|ch| SavedChainCurves {
                raw: ch
                    .buffer_audit
                    .as_ref()
                    .and_then(|b| b.charge_curve_ph55_95),
                cropped: ch
                    .cropped_buffer_audit
                    .as_ref()
                    .and_then(|b| b.charge_curve_ph55_95),
            })
            .collect();
        self.strip_titration_curves();
        let fitted = try_fit_normalized_construct_value(self, req_id, MAX_MCP_RESPONSE_BYTES)?;
        if fitted.is_none() {
            for (ch, saved) in self.report.chains.iter_mut().zip(saved_curves) {
                if let Some(ref mut buf) = ch.buffer_audit {
                    buf.charge_curve_ph55_95 = saved.raw;
                }
                if let Some(ref mut cbuf) = ch.cropped_buffer_audit {
                    cbuf.charge_curve_ph55_95 = saved.cropped;
                }
            }
        }
        Ok(fitted)
    }

    pub(super) fn truncate_dms_entries(&mut self, max_singles: usize, max_doubles: usize) {
        if let Some(ref mut dms) = self.report.dms_window {
            let before_singles = dms.top_single_mutants.len();
            let before_doubles = dms.top_double_mutants.len();
            dms.top_single_mutants.truncate(max_singles);
            dms.top_double_mutants.truncate(max_doubles);
            if dms.top_single_mutants.len() < before_singles {
                self.preview_truncated = true;
            }
            if dms.evaluated_double_mutants > 0
                && (dms.top_double_mutants.len() < before_doubles
                    || (max_doubles == 0 && dms.top_double_mutants.is_empty()))
            {
                self.preview_truncated = true;
                self.dms_double_mutants_truncated = true;
            }
        }
    }
}

/// Typed wire mirror of [`NDegronAuditDto`] omitting `recommendation` cleanly when stripped
/// instead of emitting an empty `""` placeholder (`INV-MCP-WIRE-PRIORITY-7`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct McpNDegronAuditWire {
    pub(super) first_residue: char,
    pub(super) penultimate_residue: char,
    pub(super) map_excision_probability_pct: u8,
    pub(super) map_outcome: MapExcisionOutcome,
    pub(super) ecoli_direct: HostNDegronOutcomeDto,
    pub(super) eukaryotic_direct: HostNDegronOutcomeDto,
    pub(super) ecoli_post_sumo_flush: HostNDegronOutcomeDto,
    pub(super) eukaryotic_post_sumo_flush: HostNDegronOutcomeDto,
    pub(super) tev_3c_gly_ser_scar_rescues: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommendation: Option<String>,
}

impl From<NDegronAuditDto> for McpNDegronAuditWire {
    fn from(d: NDegronAuditDto) -> Self {
        Self {
            first_residue: d.first_residue,
            penultimate_residue: d.penultimate_residue,
            map_excision_probability_pct: d.map_excision_probability_pct,
            map_outcome: d.map_outcome,
            ecoli_direct: d.ecoli_direct,
            eukaryotic_direct: d.eukaryotic_direct,
            ecoli_post_sumo_flush: d.ecoli_post_sumo_flush,
            eukaryotic_post_sumo_flush: d.eukaryotic_post_sumo_flush,
            tev_3c_gly_ser_scar_rescues: d.tev_3c_gly_ser_scar_rescues,
            recommendation: (!d.recommendation.is_empty()).then_some(d.recommendation),
        }
    }
}

/// Typed wire mirror of [`OrthologBackupDto`] omitting stripped `sequence` (`Option::None`)
/// on the MCP wire while keeping full `sequence` populated for `output_path` exports.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct McpOrthologBackupWire {
    pub(super) seq_id: u32,
    pub(super) accession: String,
    pub(super) taxon_label: String,
    pub(super) seq_len: usize,
    pub(super) pct_id_to_centroid: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) pct_id_to_query: Option<u8>,
    pub(super) tm_helices: u8,
    pub(super) gravy: f32,
    pub(super) cys_count: u16,
    pub(super) aliphatic_index: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) sequence: Option<String>,
}

impl From<OrthologBackupDto> for McpOrthologBackupWire {
    fn from(o: OrthologBackupDto) -> Self {
        Self {
            seq_id: o.seq_id,
            accession: o.accession,
            taxon_label: o.taxon_label,
            seq_len: o.seq_len,
            pct_id_to_centroid: o.pct_id_to_centroid,
            pct_id_to_query: o.pct_id_to_query,
            tm_helices: o.tm_helices,
            gravy: o.gravy,
            cys_count: o.cys_count,
            aliphatic_index: o.aliphatic_index,
            sequence: (!o.sequence.is_empty()).then_some(o.sequence),
        }
    }
}

/// Typed wire mirror of [`SynthesizedConstructVariantDto`] omitting stripped `sequence` and
/// `fasta_snippet` (`Option::None`) on the MCP wire while keeping them for `output_path` exports.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct McpSynthesizedConstructVariantWire {
    pub(super) variant_id: String,
    pub(super) label: String,
    pub(super) rationale: String,
    pub(super) crop_span: pvault_core::types::ConstructSpan1,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) mature_span: Option<pvault_core::types::ConstructSpan1>,
    pub(super) mutations_applied: Vec<VariantMutationDto>,
    pub(super) mutation_count: u16,
    pub(super) predicted_delta_sap_8a: f32,
    pub(super) mw_da: f32,
    pub(super) isoelectric_point: f32,
    pub(super) net_charge_ph74: f32,
    pub(super) gravy: f32,
    pub(super) delta_gravy: f32,
    pub(super) remaining_exposed_free_cys: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) sequence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) fasta_snippet: Option<String>,
}

impl From<SynthesizedConstructVariantDto> for McpSynthesizedConstructVariantWire {
    fn from(v: SynthesizedConstructVariantDto) -> Self {
        Self {
            variant_id: v.variant_id,
            label: v.label,
            rationale: v.rationale,
            crop_span: v.crop_span,
            mature_span: v.mature_span,
            mutations_applied: v.mutations_applied,
            mutation_count: v.mutation_count,
            predicted_delta_sap_8a: v.predicted_delta_sap_8a,
            mw_da: v.mw_da,
            isoelectric_point: v.isoelectric_point,
            net_charge_ph74: v.net_charge_ph74,
            gravy: v.gravy,
            delta_gravy: v.delta_gravy,
            remaining_exposed_free_cys: v.remaining_exposed_free_cys,
            sequence: (!v.sequence.is_empty()).then_some(v.sequence),
            fasta_snippet: (!v.fasta_snippet.is_empty()).then_some(v.fasta_snippet),
        }
    }
}

/// Typed wire mirror of [`CleavageMatureProfileDto`] carrying canonical [`McpNDegronAuditWire`]
/// (`mature_n_degron`) while supporting clean Stage 1/2 omission under `< 16,384 B` (`INV-5.1`).
#[derive(Clone, Debug, Serialize)]
pub(super) struct McpCleavageProfileWire {
    pub(super) detected_tags: Vec<DetectedTerminalTagDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) protease_site: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) bare_cassette_protease_site: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) blocked_protease_sites: Vec<BlockedProteaseSiteDto>,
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
    pub(super) mature_n_degron: Option<McpNDegronAuditWire>,
}

impl From<CleavageMatureProfileDto> for McpCleavageProfileWire {
    fn from(p: CleavageMatureProfileDto) -> Self {
        Self {
            detected_tags: p.detected_tags,
            protease_site: p.protease_site,
            bare_cassette_protease_site: p.bare_cassette_protease_site,
            blocked_protease_sites: p.blocked_protease_sites,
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
            mature_n_degron: Some(McpNDegronAuditWire::from(p.mature_n_degron)),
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) identical_chain_ids: Vec<u32>,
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
    pub(super) longest_idr: u16,
    pub(super) max_hydro_19: f32,
    pub(super) gravy: f32,
    pub(super) cys_count: u16,
    pub(super) aliphatic_index: f32,
    pub(super) net_charge_ph74: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) protein_sol_score: Option<f32>,
    pub(super) status: ConstructPreFlightStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) liability_motifs: Vec<String>,
    pub(super) compartment_hints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) cofactors: Vec<pvault_audit::CofactorAnnotationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) backup_orthologs: Vec<McpOrthologBackupWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cleavage_profile: Option<McpCleavageProfileWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) buffer_audit: Option<McpBufferAuditWire>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cropped_buffer_audit: Option<McpBufferAuditWire>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) putative_nglyc_total_count: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) recommended_variants: Vec<McpSynthesizedConstructVariantWire>,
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
            identical_chain_ids: Vec::new(),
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
            protein_sol_score: c.protein_sol_score,
            status: c.status,
            liability_motifs: c.liability_motifs,
            compartment_hints: c.compartment_hints,
            cofactors: c.cofactors,
            backup_orthologs: c
                .backup_orthologs
                .into_iter()
                .map(McpOrthologBackupWire::from)
                .collect(),
            cleavage_profile: c.cleavage_profile.map(McpCleavageProfileWire::from),
            buffer_audit: c.buffer_audit.map(McpBufferAuditWire::from),
            cropped_buffer_audit: c.cropped_buffer_audit.map(McpBufferAuditWire::from),
            boundary_cap_audit: c.boundary_cap_audit,
            soluble_core_crop: c.soluble_core_crop,
            domains: c.domains,
            template_mutations: c.template_mutations,
            putative_nglyc_positions: c.putative_nglyc_positions,
            putative_nglyc_total_count: None,
            inter_domain_linkers: c.inter_domain_linkers,
            recommended_variants: c
                .recommended_variants
                .into_iter()
                .map(McpSynthesizedConstructVariantWire::from)
                .collect(),
            violations: c.violations,
            construct_fitness: c.construct_fitness,
            surface_audit: c.surface_audit,
            construct_rescue: c
                .construct_rescue
                .and_then(|mut r| (!r.normalize_and_is_wire_empty()).then_some(r)),
            epistasis_gating_mode: c.epistasis_gating_mode,
            epistasis: c.epistasis,
        }
    }
}

impl McpChainViabilityWire {
    /// Truncates `putative_nglyc_positions` to at most `max_len`, recording the original total
    /// sequon count in `putative_nglyc_total_count` whenever elements are dropped so wire payloads
    /// never silently contradict diagnostic sequon counts (`INV-LANE1C-LOSSLESS-COMPACT-4`).
    fn truncate_putative_nglyc_positions(&mut self, max_len: usize) {
        let orig_len = self
            .putative_nglyc_total_count
            .unwrap_or(self.putative_nglyc_positions.len());
        if self.putative_nglyc_positions.len() > max_len {
            self.putative_nglyc_positions.truncate(max_len);
            if orig_len > self.putative_nglyc_positions.len() {
                self.putative_nglyc_total_count = Some(orig_len);
            }
        }
    }
}

/// Typed wire mirror of [`SharedPdbAssemblyDto`] whose Stage 0 serialization is 100% identical to
/// [`SharedPdbAssemblyDto`], while allowing compaction stages to clear `subunit_mappings` and omit
/// the empty array (`0 B`) so concise `{ pdb_id, max_pct_id_1d, max_cov_query, max_tm_score }`
/// provenance survives under `< 16,384 B` (`INV-5.1`, `INV-W1C-4`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct McpSharedPdbAssemblyWire {
    pub(super) pdb_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) subunit_mappings: Vec<PdbSubunitMappingDto>,
    pub(super) max_pct_id_1d: u8,
    pub(super) max_cov_query: u8,
    pub(super) max_tm_score: f32,
}

impl From<SharedPdbAssemblyDto> for McpSharedPdbAssemblyWire {
    fn from(a: SharedPdbAssemblyDto) -> Self {
        Self {
            pdb_id: a.pdb_id,
            subunit_mappings: a.subunit_mappings,
            max_pct_id_1d: a.max_pct_id_1d,
            max_cov_query: a.max_cov_query,
            max_tm_score: a.max_tm_score,
        }
    }
}

const MAX_POST_CROP_SUMMARY_CODES: usize = 16;
const MAX_POST_CROP_WARNING_NOTES: usize = 3;
const MAX_POST_CROP_WARNING_NOTE_CHARS: usize = 110;

fn format_post_crop_warning_note(d: &ConstructDiagnosticItemDto) -> String {
    let single_line: String = d.message.split_whitespace().collect::<Vec<_>>().join(" ");
    let first_clause = single_line
        .split_once(". ")
        .map_or(single_line.as_str(), |(head, _)| head);
    let mut note = match d.chain_id {
        Some(cid) => format!("Chain #{cid} {}: {first_clause}", d.code.as_str()),
        None => format!("{}: {first_clause}", d.code.as_str()),
    };
    truncate_utf8_chars(&mut note, MAX_POST_CROP_WARNING_NOTE_CHARS);
    note
}

/// Compact wire summary retained when Stage 1a sheds `post_crop_diagnostics` under `< 16,384 B`
/// compaction so callers are never silently blinded (`INV-W5A-MCP-WIRE-3`, `INV-LANE1C-LOSSLESS-COMPACT-4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct McpPostCropSummaryWire {
    pub(super) omitted_count: u16,
    pub(super) status: ConstructPreFlightStatus,
    pub(super) error_count: u16,
    pub(super) warning_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) non_pass_codes: Vec<AuditDiagnosticCode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) warning_notes: Vec<String>,
}

impl McpPostCropSummaryWire {
    #[must_use]
    pub(super) fn from_diagnostics(diags: &[ConstructDiagnosticItemDto]) -> Option<Self> {
        if diags.is_empty() {
            return None;
        }
        let mut error_count = 0u16;
        let mut warning_count = 0u16;
        let mut non_pass_codes = Vec::new();
        for d in diags {
            match d.severity {
                ConstructDiagnosticSeverity::Error => {
                    error_count = error_count.saturating_add(1);
                }
                ConstructDiagnosticSeverity::Warning => {
                    warning_count = warning_count.saturating_add(1);
                }
                ConstructDiagnosticSeverity::Info
                | ConstructDiagnosticSeverity::Pass
                | ConstructDiagnosticSeverity::Skipped => {}
            }
            if d.severity != ConstructDiagnosticSeverity::Pass
                && non_pass_codes.len() < MAX_POST_CROP_SUMMARY_CODES
                && !non_pass_codes.contains(&d.code)
            {
                non_pass_codes.push(d.code);
            }
        }
        let mut warning_notes = Vec::new();
        let mut seen_note_keys: BTreeSet<(Option<u32>, AuditDiagnosticCode)> = BTreeSet::new();
        for target_sev in [
            ConstructDiagnosticSeverity::Error,
            ConstructDiagnosticSeverity::Warning,
        ] {
            for d in diags {
                if warning_notes.len() >= MAX_POST_CROP_WARNING_NOTES {
                    break;
                }
                if d.severity == target_sev && seen_note_keys.insert((d.chain_id, d.code)) {
                    warning_notes.push(format_post_crop_warning_note(d));
                }
            }
        }
        let status = if error_count > 0 {
            ConstructPreFlightStatus::Error
        } else if warning_count > 0 {
            ConstructPreFlightStatus::Warning
        } else {
            ConstructPreFlightStatus::Pass
        };
        Some(Self {
            omitted_count: u16::try_from(diags.len()).unwrap_or(u16::MAX),
            status,
            error_count,
            warning_count,
            non_pass_codes,
            warning_notes,
        })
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) cofactors: Vec<pvault_audit::CofactorAnnotationDto>,
    pub(super) shared_pdb_assemblies: Vec<McpSharedPdbAssemblyWire>,
    pub(super) diagnostics: Vec<ConstructDiagnosticItemDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) post_crop_diagnostics: Vec<ConstructDiagnosticItemDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) post_crop_summary: Option<McpPostCropSummaryWire>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) skipped_codes: Vec<AuditDiagnosticCode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) diagnostics_truncated_count: Option<u16>,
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
            cofactors: r.cofactors,
            shared_pdb_assemblies: r
                .shared_pdb_assemblies
                .into_iter()
                .map(McpSharedPdbAssemblyWire::from)
                .collect(),
            diagnostics: r.diagnostics,
            post_crop_diagnostics: r.post_crop_diagnostics,
            post_crop_summary: None,
            skipped_codes: Vec::new(),
            diagnostics_truncated_count: None,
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

fn update_diagnostics_truncated_count(report: &mut McpAuditReportWire, stage0_orig_count: usize) {
    let omitted = stage0_orig_count.saturating_sub(report.diagnostics.len());
    report.diagnostics_truncated_count =
        (omitted > 0).then(|| u16::try_from(omitted).unwrap_or(u16::MAX));
}

#[inline]
fn is_pinned_diagnostic(d: &ConstructDiagnosticItemDto) -> bool {
    d.chain_id.is_none()
        || matches!(
            d.severity,
            ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
        )
}

fn push_round_robin_chain_tier(
    diags: &[ConstructDiagnosticItemDto],
    indices: &[usize],
    selected: &mut Vec<usize>,
    limit: usize,
) {
    let mut by_chain: BTreeMap<u32, VecDeque<usize>> = BTreeMap::new();
    for &idx in indices {
        if let Some(cid) = diags[idx].chain_id {
            by_chain.entry(cid).or_default().push_back(idx);
        }
    }
    while selected.len() < limit {
        let mut progressed = false;
        for q in by_chain.values_mut() {
            if selected.len() >= limit {
                break;
            }
            if let Some(idx) = q.pop_front() {
                selected.push(idx);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
}

fn select_pinned_indices(
    diags: &[ConstructDiagnosticItemDto],
    pinned: &[usize],
    limit: usize,
) -> Vec<usize> {
    if pinned.len() <= limit {
        return pinned.to_vec();
    }
    let mut selected = Vec::with_capacity(limit);
    let mut chain_errors = Vec::new();
    let mut complex_warnings = Vec::new();
    let mut chain_warnings = Vec::new();
    let mut complex_other = Vec::new();
    for &idx in pinned {
        let d = &diags[idx];
        match (d.chain_id.is_none(), d.severity) {
            (true, ConstructDiagnosticSeverity::Error) => {
                if selected.len() < limit {
                    selected.push(idx);
                }
            }
            (false, ConstructDiagnosticSeverity::Error) => chain_errors.push(idx),
            (true, ConstructDiagnosticSeverity::Warning) => complex_warnings.push(idx),
            (false, ConstructDiagnosticSeverity::Warning) => chain_warnings.push(idx),
            (true, _) => complex_other.push(idx),
            (false, _) => {}
        }
    }
    push_round_robin_chain_tier(diags, &chain_errors, &mut selected, limit);
    for idx in complex_warnings {
        if selected.len() >= limit {
            break;
        }
        selected.push(idx);
    }
    push_round_robin_chain_tier(diags, &chain_warnings, &mut selected, limit);
    for idx in complex_other {
        if selected.len() >= limit {
            break;
        }
        selected.push(idx);
    }
    selected
}

/// Deterministically compacts `diagnostics` to at most `limit` rows (`INV-6`):
/// 1. Pins all complex-level (`chain_id.is_none()`) and `Error`/`Warning` diagnostics first.
/// 2. Fills remaining budget via ascending-`chain_id` round-robin so Chain #1 never starves
///    Chains #2..#N, preserving canonical order on emitted rows.
fn compact_diagnostics_pinned_round_robin(
    diags: &mut Vec<ConstructDiagnosticItemDto>,
    limit: usize,
) {
    if diags.len() <= limit {
        return;
    }
    if limit == 0 {
        diags.clear();
        return;
    }
    let mut pinned = Vec::new();
    let mut nonpinned = Vec::new();
    for (idx, d) in diags.iter().enumerate() {
        if is_pinned_diagnostic(d) {
            pinned.push(idx);
        } else {
            nonpinned.push(idx);
        }
    }
    let mut selected = select_pinned_indices(diags, &pinned, limit);
    if selected.len() < limit && !nonpinned.is_empty() {
        push_round_robin_chain_tier(diags, &nonpinned, &mut selected, limit);
    }
    selected.sort_unstable();
    let mut keep = vec![false; diags.len()];
    for idx in selected {
        if let Some(slot) = keep.get_mut(idx) {
            *slot = true;
        }
    }
    let mut i = 0usize;
    diags.retain(|_| {
        let kept = keep[i];
        i += 1;
        kept
    });
}

#[inline]
const fn should_pin_top_shared_pdb_assembly(novelty: ConstructNoveltyStatus) -> bool {
    matches!(
        novelty,
        ConstructNoveltyStatus::AlreadySolved | ConstructNoveltyStatus::HomologComplexKnown
    )
}

fn compact_shared_pdb_assemblies_to_cap(report: &mut McpAuditReportWire, max_entries: usize) {
    for asm in &mut report.shared_pdb_assemblies {
        asm.subunit_mappings.clear();
    }
    let min_keep = usize::from(should_pin_top_shared_pdb_assembly(report.novelty_status));
    report
        .shared_pdb_assemblies
        .truncate(max_entries.max(min_keep));
}

fn trim_chain_info_round_robin(
    report: &mut McpAuditReportWire,
    max_chain_info: usize,
    stage0_orig_diag_count: usize,
) {
    let info_indices: Vec<usize> = report
        .diagnostics
        .iter()
        .enumerate()
        .filter_map(|(idx, d)| {
            (d.chain_id.is_some() && d.severity == ConstructDiagnosticSeverity::Info).then_some(idx)
        })
        .collect();
    if info_indices.len() <= max_chain_info {
        return;
    }
    let mut keep_info = Vec::with_capacity(max_chain_info);
    push_round_robin_chain_tier(
        &report.diagnostics,
        &info_indices,
        &mut keep_info,
        max_chain_info,
    );
    let mut keep = vec![true; report.diagnostics.len()];
    for &idx in &info_indices {
        keep[idx] = false;
    }
    for idx in keep_info {
        if let Some(slot) = keep.get_mut(idx) {
            *slot = true;
        }
    }
    let mut i = 0usize;
    report.diagnostics.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
    update_diagnostics_truncated_count(report, stage0_orig_diag_count);
}

/// Critical scientific abstention `Skipped` diagnostic codes that MUST remain full rows in
/// `diagnostics` during Stage 1 and Stage 2a-i compaction (`INV-W1C-8`, `INV-SCI-EXTERNAL-ORACLE-1`).
#[inline]
const fn is_critical_skipped_code(code: AuditDiagnosticCode) -> bool {
    matches!(
        code,
        AuditDiagnosticCode::Surface3dSkipped
            | AuditDiagnosticCode::CladeConservationSkipped
            | AuditDiagnosticCode::EpistasisFitnessSkipped
            | AuditDiagnosticCode::ShortPeptideHomologySkipped
            | AuditDiagnosticCode::BatchRankingSkipped
            | AuditDiagnosticCode::DmsSkipped
            | AuditDiagnosticCode::DmsWindowUnaligned
    )
}

fn push_unique_skipped_code(
    skipped_codes: &mut Vec<AuditDiagnosticCode>,
    code: AuditDiagnosticCode,
) {
    if !skipped_codes.contains(&code) {
        skipped_codes.push(code);
    }
}

fn compact_diagnostics_recording_skipped(
    report: &mut McpAuditReportWire,
    mut keep_pred: impl FnMut(&ConstructDiagnosticItemDto) -> bool,
) {
    let mut kept = Vec::with_capacity(report.diagnostics.len());
    for d in std::mem::take(&mut report.diagnostics) {
        if keep_pred(&d) {
            kept.push(d);
        } else if d.severity == ConstructDiagnosticSeverity::Skipped {
            push_unique_skipped_code(&mut report.skipped_codes, d.code);
        }
    }
    report.diagnostics = kept;
}

/// Extracts chain IDs attached to warning-bearing O2-labile Fe-S cofactors in complex-level
/// `report.cofactors` at Stage 0 BEFORE Stage 2a-i truncates `report.cofactors` to 2 entries or
/// Stage 2c clears it (`INV-SEAM-7`). Benign non-warning cofactors (`Zn2+`, `Mg2+`, etc.) are
/// intentionally excluded so they do not bloat `pinned_floor`.
fn collect_stage0_warning_cofactor_chain_ids(report: &McpAuditReportWire) -> BTreeSet<u32> {
    let mut ids = BTreeSet::new();
    for cf in &report.cofactors {
        if cf.cofactor_class == pvault_audit::CofactorClass::ProstheticMetalOrRedox
            && pvault_audit::is_o2_labile_fes_hint(&cf.label)
        {
            ids.extend(cf.chain_ids.iter().copied());
        }
    }
    ids
}

fn compact_evaluate_construct_with_limit(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
    max_bytes: usize,
) -> anyhow::Result<Value> {
    let stage0_orig_diag_count = resp.report.diagnostics.len();
    let stage0_cofactor_chain_ids = collect_stage0_warning_cofactor_chain_ids(&resp.report);
    apply_stage0_wire_hygiene(resp);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    resp.preview_truncated = true;
    apply_stage1a_compact_non_critical_skipped(resp, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage1a_shed_pass_diagnostics(resp, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage1b_compact_assemblies_and_secondary(resp, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage2a_trim_skipped_and_info(resp, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage2a_ii_drop_chain_info_and_skipped(resp, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    if apply_stage2a_iii_collapse_duplicate_homomer_chains(resp)
        && let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)?
    {
        return Ok(val);
    }

    apply_stage2b_trim_verbose_chain_substructs(resp);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage2c_clear_optional_chain_blocks(resp);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage2d_clear_rescue_and_variants(resp);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    apply_stage3a_tighten_diagnostic_prose(resp);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
        return Ok(val);
    }

    if let Some(val) =
        apply_stage3b_compact_chain_list(resp, req_id, max_bytes, &stage0_cofactor_chain_ids)?
    {
        return Ok(val);
    }

    apply_stage4_last_resort_compaction(resp, req_id, max_bytes, stage0_orig_diag_count)
}

/// Stage 0 (`preview_truncated = false`): strip raw inline `sequence`/`fasta_snippet` strings,
/// strip 17-point titration curve arrays (`charge_curve_ph55_95`, preserved in full `output_path` /
/// `download_url` exports under `INV-LANE1C-WIRE-DIET-3`), and cap pathological headers on chains
/// and diagnostics.
fn apply_stage0_wire_hygiene(resp: &mut McpEvaluateConstructResponse) {
    resp.strip_titration_curves();
    for ch in &mut resp.report.chains {
        truncate_utf8_chars(&mut ch.header, 80);
        for v in &mut ch.recommended_variants {
            v.sequence = None;
            v.fasta_snippet = None;
        }
        for orth in &mut ch.backup_orthologs {
            orth.sequence = None;
        }
    }
    for d in &mut resp.report.diagnostics {
        if let Some(ref mut hdr) = d.chain_header {
            truncate_utf8_chars(hdr, 80);
        }
    }
    for d in &mut resp.report.post_crop_diagnostics {
        if let Some(ref mut hdr) = d.chain_header {
            truncate_utf8_chars(hdr, 80);
        }
    }
}

/// Stage 1a-i (`INV-W1C-8`): compact non-critical `Skipped` rows into typed `skipped_codes`,
/// shed `post_crop_diagnostics` (retaining `post_crop_summary` + `warning_notes`), and drop empty
/// `epistasis` shells BEFORE dropping `Pass` rows or stripping `cleavage_profile`,
/// `boundary_cap_audit`, and `subunit_mappings` — always preserving critical scientific
/// abstentions in `diagnostics`.
fn apply_stage1a_compact_non_critical_skipped(
    resp: &mut McpEvaluateConstructResponse,
    stage0_orig_diag_count: usize,
) {
    let report = &mut resp.report;
    if !report.post_crop_diagnostics.is_empty() {
        report.post_crop_summary =
            McpPostCropSummaryWire::from_diagnostics(&report.post_crop_diagnostics);
        report.post_crop_diagnostics.clear();
    }
    compact_diagnostics_recording_skipped(report, |d| {
        d.severity != ConstructDiagnosticSeverity::Skipped || is_critical_skipped_code(d.code)
    });
    update_diagnostics_truncated_count(report, stage0_orig_diag_count);
    for ch in &mut report.chains {
        if let Some(ref ep) = ch.epistasis
            && ep.top_couplings.is_empty()
        {
            ch.epistasis = None;
        }
    }
}

/// Stage 1a-ii (`INV-W1C-8`): drop `Pass`-only rows while keeping critical `Skipped`, `Info`,
/// `Warning`, `Error`, `cleavage_profile`, `boundary_cap_audit`, and `subunit_mappings` intact.
fn apply_stage1a_shed_pass_diagnostics(
    resp: &mut McpEvaluateConstructResponse,
    stage0_orig_diag_count: usize,
) {
    let report = &mut resp.report;
    report
        .diagnostics
        .retain(|d| d.severity != ConstructDiagnosticSeverity::Pass);
    update_diagnostics_truncated_count(report, stage0_orig_diag_count);
}

/// Stage 1b (`INV-W1C-4`): compact `shared_pdb_assemblies` (clearing `subunit_mappings` first),
/// compact duplicate chains, trim bulky secondary arrays and narrative notes while preserving
/// ALL `recommended_variants` metadata (including `pross_conservative`/`pross_aggressive`),
/// coherent `pross_rescue_mutations` (`<= 8`), all `Error`/`Warning` diagnostics + remediations,
/// and all `Skipped` abstention notices.
fn apply_stage1b_compact_assemblies_and_secondary(
    resp: &mut McpEvaluateConstructResponse,
    stage0_orig_diag_count: usize,
) {
    resp.truncate_dms_entries(6, 4);
    let report = &mut resp.report;
    let is_single_chain = report.chains.len() <= 1;
    if is_single_chain {
        for d in &mut report.diagnostics {
            d.chain_header = None;
        }
    }
    compact_shared_pdb_assemblies_to_cap(report, 4);
    if let Some(ref mut lb) = report.batch_leaderboard {
        lb.truncate(8);
    }
    for ch in &mut report.chains {
        compact_chain_stage1b(ch, is_single_chain);
    }
    update_diagnostics_truncated_count(report, stage0_orig_diag_count);
}

fn compact_chain_stage1b(ch: &mut McpChainViabilityWire, is_single_chain: bool) {
    if !is_single_chain {
        truncate_utf8_chars(&mut ch.header, 48);
    }
    if ch.identical_to_chain_id.is_some() {
        compact_duplicate_chain_stage1(ch);
        return;
    }
    if let Some(ref mut ep) = ch.epistasis {
        ep.top_couplings.truncate(8);
    }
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
    ch.truncate_putative_nglyc_positions(if is_single_chain { 8 } else { 4 });
    ch.liability_motifs
        .truncate(if is_single_chain { 4 } else { 2 });
    ch.compartment_hints.truncate(2);
    ch.cofactors.truncate(2);
    if let Some(ref mut crop) = ch.soluble_core_crop {
        crop.topology_spans.clear();
        if crop.crop_applied && !crop.rationale.is_empty() {
            crop.rationale.truncate(1);
            truncate_utf8_chars(&mut crop.rationale[0], 160);
        } else {
            crop.rationale.clear();
        }
    }
    if is_single_chain {
        if let Some(ref mut cp) = ch.cleavage_profile
            && let Some(ref mut nd) = cp.mature_n_degron
        {
            nd.recommendation = None;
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
        surf.projected_domains
            .truncate(if is_single_chain { 4 } else { 2 });
    }
    if let Some(ref mut rescue) = ch.construct_rescue {
        let max_variant_muts = ch
            .recommended_variants
            .iter()
            .map(|v| v.mutations_applied.len())
            .max()
            .unwrap_or(0);
        let pross_cap = max_variant_muts.clamp(if is_single_chain { 2 } else { 1 }, 8);
        rescue.pross_rescue_mutations.truncate(pross_cap);
        rescue
            .serp_patches
            .truncate(if is_single_chain { 2 } else { 1 });
        rescue.rescue_note = None;
    }
    if ch
        .construct_rescue
        .as_ref()
        .is_some_and(ConstructRescueReportDto::is_wire_empty)
    {
        ch.construct_rescue = None;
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
    ch.putative_nglyc_total_count = None;
    ch.liability_motifs.clear();
    ch.compartment_hints.clear();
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
        surf.projected_domains.clear();
    }
}

/// Compacts `report.compartment_summary` without mid-word or mid-sentence slicing
/// (`INV-LANE1C-LOSSLESS-COMPACT-4`), remaining homomer-aware across the Stage 2a-iii
/// duplicate-chain collapse boundary.
fn compact_compartment_summary(resp: &mut McpEvaluateConstructResponse, max_chars: usize) {
    let report = &mut resp.report;
    if report.compartment_conflict {
        if report.compartment_summary.chars().count() > 192
            && let Some(stripped) = report
                .compartment_summary
                .strip_suffix("; verify biological co-localization.")
        {
            report.compartment_summary = format!("{stripped}.");
        }
        if report.compartment_summary.chars().count() > 192 {
            "Compartment conflict across chains (see MULTIMER_COMPARTMENT_CONFLICT)."
                .clone_into(&mut report.compartment_summary);
        }
        return;
    }
    if report.compartment_summary.chars().count() <= max_chars {
        return;
    }
    let total_chains = resp.chain_count.unwrap_or(report.chains.len());
    let canonical_chains = report
        .chains
        .iter()
        .filter(|ch| ch.identical_to_chain_id.is_none())
        .count();
    let is_homomer = total_chains > 1 && canonical_chains == 1;
    report.compartment_summary = if total_chains <= 1 {
        "Monomer (inter-chain pairing N/A).".to_owned()
    } else if is_homomer {
        format!("Homo-oligomer ({total_chains} copies; pairing N/A).")
    } else if report.paired_species_count > 0 {
        format!(
            "{} paired species ({} operon pairs).",
            report.paired_species_count, report.operon_pair_count
        )
    } else {
        format!("0 paired species across {total_chains} chains.")
    };
}

/// Stage 2a-i (`INV-W1C-4`, `INV-SCI-EXTERNAL-ORACLE-1`): shed non-critical chain `Skipped`
/// diagnostics (preserving `CLADE_CONSERVATION_SKIPPED`, `SHORT_PEPTIDE_HOMOLOGY_SKIPPED`, and
/// complex-level `Skipped`), round-robin trim chain `Info` rows, strip non-Error/Warning
/// remediations and redundant `chain_header`, and cap `shared_pdb_assemblies` to top-2 compact.
fn apply_stage2a_trim_skipped_and_info(
    resp: &mut McpEvaluateConstructResponse,
    stage0_orig_diag_count: usize,
) {
    if resp.exported_path.is_some() {
        resp.output_path = None;
    }
    resp.truncate_dms_entries(3, 2);
    {
        let report = &mut resp.report;
        compact_diagnostics_recording_skipped(report, |d| {
            d.chain_id.is_none()
                || matches!(
                    d.severity,
                    ConstructDiagnosticSeverity::Error
                        | ConstructDiagnosticSeverity::Warning
                        | ConstructDiagnosticSeverity::Info
                )
                || is_critical_skipped_code(d.code)
        });
        trim_chain_info_round_robin(report, 4, stage0_orig_diag_count);
        update_diagnostics_truncated_count(report, stage0_orig_diag_count);
        for d in &mut report.diagnostics {
            if !matches!(
                d.severity,
                ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
            ) {
                d.remediation = None;
            }
            if d.chain_id.is_some() {
                d.chain_header = None;
            }
        }
        report.cofactors.truncate(2);
        compact_shared_pdb_assemblies_to_cap(report, 2);
        if let Some(ref mut lb) = report.batch_leaderboard {
            lb.truncate(4);
        }
    }
    compact_compartment_summary(resp, 64);
}

/// Stage 2a-iii (`INV-W5A-MCP-WIRE-3`): collapse duplicate homomer chains (`identical_to_chain_id`)
/// onto their canonical representative (`identical_chain_ids`, sorted ascending) and record the
/// original uncollapsed `chain_count` BEFORE Stage 2b..2d strip representative substructs or Stage
/// 3b drops unique chains. Fail-safe: duplicates pointing to missing, self, or non-canonical IDs
/// are retained untouched.
fn apply_stage2a_iii_collapse_duplicate_homomer_chains(
    resp: &mut McpEvaluateConstructResponse,
) -> bool {
    use std::collections::BTreeSet;

    let canonical_ids: BTreeSet<u32> = resp
        .report
        .chains
        .iter()
        .filter(|ch| ch.identical_to_chain_id.is_none())
        .map(|ch| ch.chain_id)
        .collect();
    let mut duplicates_by_rep: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for ch in &resp.report.chains {
        if let Some(rep_id) = ch.identical_to_chain_id
            && rep_id != ch.chain_id
            && canonical_ids.contains(&rep_id)
        {
            duplicates_by_rep
                .entry(rep_id)
                .or_default()
                .push(ch.chain_id);
        }
    }
    if duplicates_by_rep.is_empty() {
        return false;
    }

    resp.chain_count.get_or_insert(resp.report.chains.len());
    resp.report.chains.retain(|ch| {
        !ch.identical_to_chain_id
            .is_some_and(|rep_id| rep_id != ch.chain_id && canonical_ids.contains(&rep_id))
    });
    for ch in &mut resp.report.chains {
        if let Some(mut dup_ids) = duplicates_by_rep.remove(&ch.chain_id) {
            ch.identical_chain_ids.append(&mut dup_ids);
            ch.identical_chain_ids.sort_unstable();
            ch.identical_chain_ids.dedup();
        }
    }
    true
}

/// Stage 2a-ii: drop remaining chain `Skipped` and `Info` diagnostics while preserving complex
/// non-Pass diagnostics and ALL `Error`/`Warning` diagnostics with full `remediation`.
fn apply_stage2a_ii_drop_chain_info_and_skipped(
    resp: &mut McpEvaluateConstructResponse,
    stage0_orig_diag_count: usize,
) {
    let report = &mut resp.report;
    compact_diagnostics_recording_skipped(report, |d| {
        d.chain_id.is_none()
            || matches!(
                d.severity,
                ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
            )
    });
    update_diagnostics_truncated_count(report, stage0_orig_diag_count);
}

/// Stage 2b (`INV-W1C-4`): clear verbose per-chain sub-structs (`cleavage_profile`,
/// `boundary_cap_audit`, `cropped_buffer_audit`, `soluble_core_crop`, secondary arrays,
/// coordinate arrays on `surface_audit` while preserving `template_accession`/`template_source`)
/// BEFORE dropping `recommended_variants`, top-1 `shared_pdb_assemblies`, or any `Error`/`Warning`.
fn apply_stage2b_trim_verbose_chain_substructs(resp: &mut McpEvaluateConstructResponse) {
    let report = &mut resp.report;
    let is_single_chain = report.chains.len() <= 1;
    compact_shared_pdb_assemblies_to_cap(
        report,
        usize::from(should_pin_top_shared_pdb_assembly(report.novelty_status)),
    );
    for ch in &mut report.chains {
        ch.cleavage_profile = None;
        ch.boundary_cap_audit = None;
        ch.cropped_buffer_audit = None;
        ch.soluble_core_crop = None;
        ch.backup_orthologs.clear();
        ch.violations.clear();
        ch.inter_domain_linkers.clear();
        ch.domains.clear();
        ch.template_mutations.clear();
        ch.truncate_putative_nglyc_positions(0);
        ch.liability_motifs.clear();
        ch.compartment_hints.clear();
        ch.cofactors.clear();
        if is_single_chain {
            if let Some(ref mut ep) = ch.epistasis {
                ep.top_couplings.clear();
            }
        } else {
            ch.epistasis = None;
        }
        if let Some(ref mut surf) = ch.surface_audit {
            surf.disulfide_pairs_total_count = surf
                .disulfide_pairs_total_count
                .max(u16::try_from(surf.disulfide_pairs.len()).unwrap_or(u16::MAX));
            surf.exposed_free_cysteines.clear();
            surf.disulfide_pairs.clear();
            surf.projected_domains.clear();
        }
        for v in &mut ch.recommended_variants {
            truncate_utf8_chars(&mut v.rationale, 64);
        }
    }
}

/// Stage 2c (`INV-W1C-4`): clear remaining optional per-chain sub-structs (`buffer_audit`,
/// `construct_fitness`, `surface_audit`, `epistasis`, `report.cofactors`) ahead of
/// `recommended_variants`, `construct_rescue`, and `Error`/`Warning` diagnostics.
fn apply_stage2c_clear_optional_chain_blocks(resp: &mut McpEvaluateConstructResponse) {
    resp.truncate_dms_entries(1, 1);
    {
        let report = &mut resp.report;
        report.cofactors.clear();
        if let Some(ref mut lb) = report.batch_leaderboard {
            lb.truncate(2);
        }
        for ch in &mut report.chains {
            ch.buffer_audit = None;
            ch.construct_fitness = None;
            ch.surface_audit = None;
            ch.epistasis = None;
            ch.putative_nglyc_total_count = None;
        }
    }
    compact_compartment_summary(resp, 48);
}

/// Stage 2d (`INV-W1C-4`): clear `construct_rescue` and `recommended_variants` together
/// (preserving rescue/variant coherence; zero empty `{}` shells) while keeping ALL `Error`/`Warning`
/// diagnostics with concise `remediation` and top-1 compact `shared_pdb_assemblies`.
fn apply_stage2d_clear_rescue_and_variants(resp: &mut McpEvaluateConstructResponse) {
    for ch in &mut resp.report.chains {
        ch.recommended_variants.clear();
        ch.construct_rescue = None;
    }
}

#[inline]
const fn is_self_attributing_complex_diagnostic(d: &ConstructDiagnosticItemDto) -> bool {
    d.chain_id.is_none()
        && matches!(
            d.code,
            AuditDiagnosticCode::MultimerCompartmentConflict
                | AuditDiagnosticCode::ComplexBufferPhConflict
                | AuditDiagnosticCode::ComplexBufferPhNarrowWindow
        )
}

/// Stage 3a: tighten diagnostic `message` and `remediation` prose while keeping ALL `Error`/
/// `Warning` diagnostics with concise `remediation` and preserving self-attributing offending
/// chain IDs (`INV-W5A-SELF-ATTRIB-1`).
fn apply_stage3a_tighten_diagnostic_prose(resp: &mut McpEvaluateConstructResponse) {
    for d in &mut resp.report.diagnostics {
        let max_msg_chars = if is_self_attributing_complex_diagnostic(d) {
            220
        } else {
            120
        };
        truncate_utf8_chars(&mut d.message, max_msg_chars);
        if let Some(ref mut rem) = d.remediation {
            truncate_utf8_chars(rem, 96);
        }
    }
    for ch in &mut resp.report.chains {
        if let Some(ref mut crop) = ch.soluble_core_crop
            && crop.crop_applied
            && !crop.rationale.is_empty()
        {
            crop.rationale.truncate(1);
            truncate_utf8_chars(&mut crop.rationale[0], 96);
        }
    }
}

/// Collects every `chain_id` referenced by retained `Error`/`Warning` diagnostics (`d.chain_id`
/// and `d.chain_ids`) plus Stage-0 warning-bearing complex cofactor `chain_ids` (O2-labile Fe-S
/// clusters) whenever `FE_S_CLUSTER_O2_LABILE_WARN` is active (`INV-SEAM-7`).
fn collect_referenced_chain_ids(
    report: &McpAuditReportWire,
    stage0_warning_cofactor_chain_ids: &BTreeSet<u32>,
) -> BTreeSet<u32> {
    let mut referenced = BTreeSet::new();
    let mut has_fes_warning = false;
    for d in &report.diagnostics {
        if matches!(
            d.severity,
            ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
        ) {
            if let Some(cid) = d.chain_id {
                referenced.insert(cid);
            }
            referenced.extend(d.chain_ids.iter().copied());
            if d.code == AuditDiagnosticCode::FeSClusterO2LabileWarn {
                has_fes_warning = true;
            }
        }
    }
    if has_fes_warning {
        referenced.extend(stage0_warning_cofactor_chain_ids.iter().copied());
    }
    referenced
}

#[inline]
fn chain_matches_referenced_ids(ch: &McpChainViabilityWire, referenced: &BTreeSet<u32>) -> bool {
    referenced.contains(&ch.chain_id)
        || ch
            .identical_chain_ids
            .iter()
            .any(|id| referenced.contains(id))
}

fn sort_chains_by_compaction_priority(
    resp: &mut McpEvaluateConstructResponse,
    referenced: &BTreeSet<u32>,
) -> usize {
    let preserve_chain_1_epistasis = resp
        .report
        .chains
        .first()
        .is_some_and(|c| c.epistasis.is_some());
    let is_pinned = |ch: &McpChainViabilityWire| -> bool {
        (preserve_chain_1_epistasis && ch.chain_id == 1)
            || chain_matches_referenced_ids(ch, referenced)
            || ch.status == ConstructPreFlightStatus::Error
    };
    resp.report.chains.sort_by_key(|ch| {
        let pinned = is_pinned(ch);
        let pin_first = u8::from(!(preserve_chain_1_epistasis && ch.chain_id == 1));
        let is_duplicate = u8::from(ch.identical_to_chain_id.is_some());
        let rank = match ch.status {
            ConstructPreFlightStatus::Error => 0u8,
            ConstructPreFlightStatus::Warning => 1u8,
            ConstructPreFlightStatus::Pass => 2u8,
        };
        (!pinned, pin_first, is_duplicate, rank, ch.chain_id)
    });
    resp.report.chains.iter().filter(|ch| is_pinned(ch)).count()
}

/// Stage 3b (`INV-SEAM-7`): compact unreferenced `chains[]` (`chain_count = Some(orig_len)`)
/// BEFORE dropping any `Error`/`Warning` diagnostic or stripping `Error`/`Warning` remediations,
/// while strictly pinning every chain referenced by retained `Error`/`Warning` diagnostics or
/// Stage-0 complex cofactors (including Stage-2a-iii collapsed homomer representatives).
fn apply_stage3b_compact_chain_list(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
    max_bytes: usize,
    stage0_cofactor_chain_ids: &BTreeSet<u32>,
) -> anyhow::Result<Option<Value>> {
    if resp.report.chains.len() <= 1 {
        return Ok(None);
    }
    resp.chain_count.get_or_insert(resp.report.chains.len());
    let referenced = collect_referenced_chain_ids(&resp.report, stage0_cofactor_chain_ids);
    let pinned_floor = sort_chains_by_compaction_priority(resp, &referenced).max(1);
    for max_chains in [8usize, 4, 2, 1] {
        let target = max_chains.max(pinned_floor);
        if resp.report.chains.len() > target {
            resp.report.chains.truncate(target);
            if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
                return Ok(Some(val));
            }
        }
    }
    if resp.report.chains.len() > pinned_floor {
        resp.report.chains.truncate(pinned_floor);
        if let Some(val) = try_fit_normalized_construct_value(resp, req_id, max_bytes)? {
            return Ok(Some(val));
        }
    }
    Ok(None)
}

/// Stage 4 (Absolute last resort): strip warning remediations -> strip error remediations &
/// tighten messages -> drop complex non-Error/Warning -> pinned round-robin compact `Error`/
/// `Warning` -> drop remaining chains -> clear diagnostics, while NEVER emptying
/// `shared_pdb_assemblies` to `[]` under `AlreadySolved` / `HomologComplexKnown`.
fn apply_stage4_last_resort_compaction(
    resp: &mut McpEvaluateConstructResponse,
    req_id: &Value,
    max_bytes: usize,
    stage0_orig_diag_count: usize,
) -> anyhow::Result<Value> {
    let limit = max_bytes.min(MAX_MCP_RESPONSE_BYTES);
    for d in &mut resp.report.diagnostics {
        if d.severity != ConstructDiagnosticSeverity::Error {
            d.remediation = None;
        }
    }
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
        return Ok(val);
    }

    for d in &mut resp.report.diagnostics {
        d.remediation = None;
        let max_msg_chars = if is_self_attributing_complex_diagnostic(d) {
            220
        } else {
            80
        };
        truncate_utf8_chars(&mut d.message, max_msg_chars);
    }
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
        return Ok(val);
    }

    compact_diagnostics_recording_skipped(&mut resp.report, |d| {
        matches!(
            d.severity,
            ConstructDiagnosticSeverity::Error | ConstructDiagnosticSeverity::Warning
        )
    });
    update_diagnostics_truncated_count(&mut resp.report, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
        return Ok(val);
    }

    for diag_cap in [16usize, 8, 4, 2] {
        compact_diagnostics_pinned_round_robin(&mut resp.report.diagnostics, diag_cap);
        update_diagnostics_truncated_count(&mut resp.report, stage0_orig_diag_count);
        if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
            return Ok(val);
        }
    }

    if resp.report.chains.len() > 1 {
        resp.chain_count.get_or_insert(resp.report.chains.len());
        for max_chains in [8usize, 4, 2, 1] {
            if resp.report.chains.len() > max_chains {
                resp.report.chains.truncate(max_chains);
                if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
                    return Ok(val);
                }
            }
        }
    }

    if !resp.report.chains.is_empty() {
        resp.chain_count.get_or_insert(resp.report.chains.len());
        resp.report.chains.clear();
        if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
            return Ok(val);
        }
    }

    resp.report.diagnostics.clear();
    update_diagnostics_truncated_count(&mut resp.report, stage0_orig_diag_count);
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
        return Ok(val);
    }
    resp.report.skipped_codes.clear();
    if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
        return Ok(val);
    }
    if let Some(ref mut pcs) = resp.report.post_crop_summary
        && !pcs.warning_notes.is_empty()
    {
        pcs.warning_notes.clear();
        if let Some(val) = try_fit_normalized_construct_value(resp, req_id, limit)? {
            return Ok(val);
        }
    }
    resp.report.post_crop_summary = None;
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
            protein_sol_score: Some(0.512),
            status: ConstructPreFlightStatus::Warning,
            liability_motifs: Vec::new(),
            compartment_hints: Vec::new(),
            cofactors: Vec::new(),
            backup_orthologs: Vec::new(),
            cleavage_profile: Some(evaluate_cleavage_and_mature_profile(
                poly,
                ConstructCompartmentIntent::Cytosolic,
            )),
            buffer_audit: Some(evaluate_isoelectric_buffer_audit(&seq)),
            cropped_buffer_audit: Some(evaluate_isoelectric_buffer_audit(&seq[15..])),
            boundary_cap_audit: Some(evaluate_terminal_boundary_caps(poly, 1, 60)),
            soluble_core_crop: Some(crop),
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
                coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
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
            cofactors: Vec::new(),
            shared_pdb_assemblies: Vec::new(),
            diagnostics: Vec::new(),
            post_crop_diagnostics: Vec::new(),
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
        let pre_export_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            pre_export_val["chains"][0]["buffer_audit"]["charge_curve_ph55_95"]
                .as_array()
                .map(Vec::len),
            Some(17),
            "Pre-compaction full JSON export must preserve 17-point buffer_audit titration curve"
        );
        assert_eq!(
            pre_export_val["chains"][0]["cropped_buffer_audit"]["charge_curve_ph55_95"]
                .as_array()
                .map(Vec::len),
            Some(17),
            "Pre-compaction full JSON export must preserve 17-point cropped_buffer_audit titration curve"
        );

        let stage0_val = compact_evaluate_construct_for_id(&mut resp.clone(), &json!(1)).unwrap();
        assert!(
            stage0_val["chains"][0]["buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none(),
            "Stage 0 default MCP wire diet must strip buffer_audit.charge_curve_ph55_95"
        );
        assert!(
            stage0_val["chains"][0]["cropped_buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none(),
            "Stage 0 default MCP wire diet must strip cropped_buffer_audit.charge_curve_ph55_95"
        );
        assert!(stage0_val["chains"][0]["buffer_audit"]["charge_epps_ph85"].is_number());
        assert!(stage0_val["chains"][0]["cropped_buffer_audit"]["charge_epps_ph85"].is_number());

        let orig_cnt = resp.report.diagnostics.len();
        apply_stage0_wire_hygiene(&mut resp);
        apply_stage1a_compact_non_critical_skipped(&mut resp, orig_cnt);
        apply_stage1a_shed_pass_diagnostics(&mut resp, orig_cnt);
        apply_stage1b_compact_assemblies_and_secondary(&mut resp, orig_cnt);
        let stage1_val = serde_json::to_value(&resp).unwrap();
        assert!(
            stage1_val["chains"][0]["buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none(),
            "Stage 1 must keep bulk buffer titration curves stripped"
        );
        assert!(
            stage1_val["chains"][0]["cropped_buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none(),
            "Stage 1 must keep cropped buffer titration curves stripped"
        );
        assert!(
            stage1_val["chains"][0].get("epistasis").is_none(),
            "Stage 1 must strip empty epistasis shells (top_couplings: [])"
        );
        assert!(stage1_val["chains"][0]["cropped_buffer_audit"]["charge_epps_ph85"].is_number());
        assert_eq!(
            stage1_val["chains"][0]["soluble_core_crop"]["removed_functional_motifs"]
                .as_array()
                .map(Vec::len),
            Some(1)
        );

        apply_stage2a_trim_skipped_and_info(&mut resp, orig_cnt);
        apply_stage2a_ii_drop_chain_info_and_skipped(&mut resp, orig_cnt);
        let stage2a_val = serde_json::to_value(&resp).unwrap();
        assert!(stage2a_val["chains"][0]["cropped_buffer_audit"]["charge_epps_ph85"].is_number());
        assert_eq!(
            stage2a_val["chains"][0]["soluble_core_crop"]["removed_functional_motifs"]
                .as_array()
                .map(Vec::len),
            Some(1)
        );

        apply_stage2b_trim_verbose_chain_substructs(&mut resp);
        let stage2b_val = serde_json::to_value(&resp).unwrap();
        assert!(
            stage2b_val["chains"][0]
                .get("cropped_buffer_audit")
                .is_none()
        );
        assert!(stage2b_val["chains"][0].get("soluble_core_crop").is_none());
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

    fn mk_compaction_diag(
        chain_id: Option<u32>,
        sev: ConstructDiagnosticSeverity,
        cat: pvault_core::biophysics::ConstructDiagnosticCategory,
        code: AuditDiagnosticCode,
    ) -> ConstructDiagnosticItemDto {
        ConstructDiagnosticItemDto {
            severity: sev,
            category: cat,
            chain_id,
            chain_ids: Vec::new(),
            chain_header: chain_id.map(|id| format!("CHAIN_{id}")),
            span: None,
            code,
            message: format!("Diagnostic {} for chain {chain_id:?}", code.as_str()),
            remediation: Some("Remediation text".to_owned()),
            action_kind: None,
            action_payload: None,
        }
    }

    fn mk_var_mut(pos1: u16, wt: Residue, alt: Residue) -> VariantMutationDto {
        VariantMutationDto {
            expressed_pos: pvault_core::types::ConstructPos1::new(pos1).expect("pos1"),
            wt,
            alt,
        }
    }

    #[test]
    fn pinned_round_robin_compaction_prevents_chain_starvation() {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut diags = vec![
            mk_compaction_diag(
                None,
                Sev::Info,
                Cat::StructuralNovelty,
                Code::PdbAlreadySolved,
            ),
            mk_compaction_diag(
                Some(6),
                Sev::Warning,
                Cat::TopologyAndIntent,
                Code::LongDisorderedSegment,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::SurfaceAndDisulfide,
                Code::ConservedCladeDivergenceInfo,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::BufferAndIsoelectric,
                Code::IsoelectricCrashPh74,
            ),
            mk_compaction_diag(
                Some(2),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            ),
            mk_compaction_diag(
                Some(3),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            ),
            mk_compaction_diag(
                Some(4),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            ),
            mk_compaction_diag(
                Some(5),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            ),
        ];

        compact_diagnostics_pinned_round_robin(&mut diags, 7);
        assert_eq!(diags.len(), 7);
        assert!(diags.iter().any(|d| d.code == Code::PdbAlreadySolved));
        assert!(
            diags
                .iter()
                .any(|d| d.chain_id == Some(6) && d.code == Code::LongDisorderedSegment)
        );
        for cid in 1..=5u32 {
            assert!(
                diags.iter().any(|d| d.chain_id == Some(cid)),
                "Chain #{cid} must not be starved by Chain #1: {diags:?}"
            );
        }
    }

    #[test]
    fn cumulative_diagnostics_truncated_count_conserved_across_stages_under_16kib() {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut report = make_stage2_test_report();
        report.diagnostics = vec![
            mk_compaction_diag(
                None,
                Sev::Info,
                Cat::StructuralNovelty,
                Code::PdbAlreadySolved,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::TopologyAndIntent,
                Code::LongDisorderedSegment,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Pass,
                Cat::BufferAndIsoelectric,
                Code::BufferSolubilityPh74Pass,
            ),
        ];
        for i in 0..18u32 {
            let mut d = mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            );
            d.message = format!("Info row #{i} for compaction budget test.");
            report.diagnostics.push(d);
        }
        let orig_total = report.diagnostics.len();

        let mut fit_resp =
            McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), report.clone());
        let fit_val = compact_evaluate_construct_for_id(&mut fit_resp, &json!(1)).unwrap();
        assert!(fit_val.get("diagnostics_truncated_count").is_none());
        assert!(fit_val.get("cofactor_summary").is_none());
        assert!(fit_val["chains"][0].get("cofactor_hints").is_none());
        assert!(fit_val["chains"][0].get("liability_motifs").is_none());
        assert!(fit_val["chains"][0].get("backup_orthologs").is_none());
        let raw_report_json = serde_json::to_value(&report).unwrap();
        assert!(raw_report_json.get("cofactor_summary").is_none());
        assert!(raw_report_json["chains"][0].get("cofactor_hints").is_none());
        assert!(
            raw_report_json["chains"][0]
                .get("liability_motifs")
                .is_none()
        );
        assert!(
            raw_report_json["chains"][0]
                .get("backup_orthologs")
                .is_none()
        );

        let assert_conserved = |r: &McpAuditReportWire| {
            assert_eq!(
                r.diagnostics.len() + usize::from(r.diagnostics_truncated_count.unwrap_or(0)),
                orig_total
            );
        };
        let mut resp =
            McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), report.clone());
        apply_stage1a_compact_non_critical_skipped(&mut resp, orig_total);
        apply_stage1a_shed_pass_diagnostics(&mut resp, orig_total);
        apply_stage1b_compact_assemblies_and_secondary(&mut resp, orig_total);
        assert_conserved(&resp.report);
        apply_stage2a_trim_skipped_and_info(&mut resp, orig_total);
        apply_stage2a_ii_drop_chain_info_and_skipped(&mut resp, orig_total);
        apply_stage2b_trim_verbose_chain_substructs(&mut resp);
        assert!(
            resp.report
                .diagnostics
                .iter()
                .any(|d| d.code == Code::PdbAlreadySolved),
            "Stage 2 must retain complex-level non-Pass diagnostics: {:?}",
            resp.report.diagnostics
        );
        assert_conserved(&resp.report);
        apply_stage2c_clear_optional_chain_blocks(&mut resp);
        apply_stage2d_clear_rescue_and_variants(&mut resp);
        apply_stage3a_tighten_diagnostic_prose(&mut resp);
        assert_conserved(&resp.report);

        let mut s4_resp =
            McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), report);
        let compact_val =
            compact_evaluate_construct_with_limit(&mut s4_resp, &json!(99), 2_048).unwrap();
        let wrapped = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(99), &compact_val)
            .unwrap();
        assert!(serde_json::to_string(&wrapped).unwrap().len() < MAX_MCP_RESPONSE_BYTES);
        let kept = compact_val["diagnostics"].as_array().map_or(0, Vec::len);
        let trunc = usize::try_from(
            compact_val["diagnostics_truncated_count"]
                .as_u64()
                .unwrap_or(0),
        )
        .unwrap_or(0);
        assert_eq!(kept + trunc, orig_total);
    }

    #[test]
    fn provenance_enum_serde_wire_strings_match_as_str() {
        use pvault_audit::CofactorProvenance;
        use pvault_core::biophysics::DisorderSpanProvenance;
        use pvault_core::types::CofactorClass;

        for prov in [
            DisorderSpanProvenance::Confirmed3d,
            DisorderSpanProvenance::Fallback1d,
        ] {
            let val = serde_json::to_value(prov).unwrap();
            assert_eq!(val.as_str(), Some(prov.as_str()));
            let rt: DisorderSpanProvenance = serde_json::from_value(val).unwrap();
            assert_eq!(rt, prov);
        }
        assert_eq!(
            serde_json::to_value(DisorderSpanProvenance::Confirmed3d).unwrap(),
            json!("confirmed_3d")
        );
        assert_eq!(
            serde_json::to_value(DisorderSpanProvenance::Fallback1d).unwrap(),
            json!("fallback_1d")
        );

        for prov in [
            CofactorProvenance::Motif1d,
            CofactorProvenance::Geometry3d,
            CofactorProvenance::PdbHolo,
        ] {
            let val = serde_json::to_value(prov).unwrap();
            assert_eq!(val.as_str(), Some(prov.as_str()));
            let rt: CofactorProvenance = serde_json::from_value(val).unwrap();
            assert_eq!(rt, prov);
        }
        assert_eq!(
            serde_json::to_value(CofactorProvenance::Motif1d).unwrap(),
            json!("motif_1d")
        );
        assert_eq!(
            serde_json::to_value(CofactorProvenance::Geometry3d).unwrap(),
            json!("geometry_3d")
        );
        assert_eq!(
            serde_json::to_value(CofactorProvenance::PdbHolo).unwrap(),
            json!("pdb_holo")
        );
        assert_eq!(
            serde_json::to_value(CofactorClass::SmallMoleculeLigandOrInhibitor).unwrap(),
            json!("small_molecule_ligand_or_inhibitor")
        );

        let orth_with_qid = OrthologBackupDto {
            seq_id: 42,
            accession: "Q9SOLUBLE".to_owned(),
            taxon_label: "Escherichia coli".to_owned(),
            seq_len: 100,
            pct_id_to_centroid: 74,
            pct_id_to_query: Some(92),
            tm_helices: 0,
            gravy: -0.45,
            cys_count: 0,
            aliphatic_index: 88.0,
            sequence: String::new(),
        };
        let orth_val = serde_json::to_value(&orth_with_qid).unwrap();
        assert_eq!(orth_val["pct_id_to_query"], json!(92));
        assert_eq!(orth_val["pct_id_to_centroid"], json!(74));

        let orth_legacy = OrthologBackupDto {
            pct_id_to_query: None,
            ..orth_with_qid
        };
        let orth_legacy_val = serde_json::to_value(&orth_legacy).unwrap();
        assert!(orth_legacy_val.get("pct_id_to_query").is_none());
    }

    fn make_wire_hygiene_test_report(long_msg: &str, long_rem: &str) -> ConstructAuditReportDto {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;
        use pvault_core::epistasis::{DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget};
        use pvault_core::types::{CentroidCol1, ConstructSpan1};

        let mut report = make_stage2_test_report();
        report.chains[0].construct_rescue = Some(ConstructRescueReportDto {
            pross_rescue_mutations: Vec::new(),
            serp_patches: Vec::new(),
            rescue_note: Some("Rescue note".to_owned()),
        });
        report.chains[0]
            .recommended_variants
            .push(SynthesizedConstructVariantDto {
                variant_id: "v1".to_owned(),
                label: "Cropped".to_owned(),
                rationale: "Trim IDR".to_owned(),
                crop_span: ConstructSpan1::from_raw_1based(1, 60).unwrap(),
                mature_span: None,
                mutations_applied: Vec::new(),
                mutation_count: 0,
                predicted_delta_sap_8a: 0.0,
                mw_da: 6500.0,
                isoelectric_point: 6.1,
                net_charge_ph74: -4.0,
                gravy: -0.5,
                delta_gravy: 0.0,
                remaining_exposed_free_cys: 0,
                sequence: "ACDEFGHIKLMNPQRSTVWY".to_owned(),
                fasta_snippet: ">v1\nACDEFGHIKLMNPQRSTVWY\n".to_owned(),
            });
        report.chains[0].backup_orthologs.push(OrthologBackupDto {
            seq_id: 7,
            accession: "Q9ORTH".to_owned(),
            taxon_label: "E. coli".to_owned(),
            seq_len: 60,
            pct_id_to_centroid: 82,
            pct_id_to_query: Some(88),
            tm_helices: 0,
            gravy: -0.4,
            cys_count: 0,
            aliphatic_index: 82.0,
            sequence: "ACDEFGHIKLMNPQRSTVWY".to_owned(),
        });
        report.diagnostics.push(ConstructDiagnosticItemDto {
            severity: Sev::Warning,
            category: Cat::TopologyAndIntent,
            chain_id: Some(1),
            chain_ids: Vec::new(),
            chain_header: Some("Q9SCY5".to_owned()),
            span: None,
            code: AuditDiagnosticCode::LongDisorderedSegment,
            message: long_msg.to_owned(),
            remediation: Some(long_rem.to_owned()),
            action_kind: None,
            action_payload: None,
        });
        let mk_double = |rank: u16| DmsDoubleMutantEntry {
            rank,
            centroid_col_i: CentroidCol1::new(1).unwrap(),
            construct_pos_i: None,
            wt_i: 'A',
            mut_i: 'G',
            centroid_col_j: CentroidCol1::new(2).unwrap(),
            construct_pos_j: None,
            wt_j: 'C',
            mut_j: 'S',
            mutation_code: "A1G+C2S".to_owned(),
            composite_score: 0.7,
            delta_log_odds: 0.5,
            epistatic_synergy: 0.2,
            mutual_info_apc_bits: 0.15,
        };
        report.dms_window = Some(WindowedDmsReport {
            target: DmsWindowTarget::Centroid {
                span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 10).unwrap(),
            },
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 10),
            window_cols: 10,
            evaluated_single_mutants: 190,
            evaluated_double_mutants: 500,
            mutable_columns_count: 10,
            locked_columns_count: 0,
            locked_columns_hex: String::new(),
            top_single_mutants: vec![DmsSingleMutantEntry {
                rank: 1,
                centroid_col: CentroidCol1::new(1).unwrap(),
                construct_pos: None,
                wt_aa: 'A',
                mut_aa: 'G',
                mutation_code: "A1G".to_owned(),
                composite_score: 0.6,
                delta_log_odds: 0.5,
                epistatic_penalty: 0.1,
                ultraconserved: false,
            }],
            top_double_mutants: (1..=6u16).map(mk_double).collect(),
        });
        report
    }

    #[test]
    fn mcp_wire_hygiene_and_compaction_priority_preserve_diagnostics_and_flag_dms_truncation() {
        let long_msg = "Long actionable warning message explaining why this conserved active-site or solubility defect must not be truncated mid-sentence during Stage 1 compaction when bulk curve floats can be stripped first.";
        let long_rem =
            "Full wet-lab remediation protocol retained intact through Stage 1 and Stage 2.";
        let report = make_wire_hygiene_test_report(long_msg, long_rem);

        let mut resp =
            McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), report.clone());
        let stage0_val = compact_evaluate_construct_for_id(&mut resp.clone(), &json!(1)).unwrap();
        assert!(
            stage0_val["chains"][0]["construct_rescue"]
                .get("n_degron_audit")
                .is_none()
        );
        assert!(stage0_val["chains"][0]["cleavage_profile"]["mature_n_degron"].is_object());
        assert!(
            stage0_val["chains"][0]["recommended_variants"][0]
                .get("sequence")
                .is_none()
        );
        assert!(
            stage0_val["chains"][0]["recommended_variants"][0]
                .get("fasta_snippet")
                .is_none()
        );
        assert!(
            stage0_val["chains"][0]["backup_orthologs"][0]
                .get("sequence")
                .is_none()
        );

        let orig_cnt = resp.report.diagnostics.len();
        apply_stage0_wire_hygiene(&mut resp);
        apply_stage1a_compact_non_critical_skipped(&mut resp, orig_cnt);
        apply_stage1a_shed_pass_diagnostics(&mut resp, orig_cnt);
        apply_stage1b_compact_assemblies_and_secondary(&mut resp, orig_cnt);
        let stage1_val = serde_json::to_value(&resp).unwrap();
        assert!(
            stage1_val["chains"][0]["buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none()
        );
        assert!(
            stage1_val["chains"][0]["cropped_buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none()
        );
        assert!(stage1_val["chains"][0].get("epistasis").is_none());
        assert!(
            stage1_val["chains"][0]["cleavage_profile"]["mature_n_degron"]
                .get("recommendation")
                .is_none()
        );
        assert_eq!(
            stage1_val["diagnostics"][0]["message"].as_str(),
            Some(long_msg)
        );
        assert_eq!(
            stage1_val["diagnostics"][0]["remediation"].as_str(),
            Some(long_rem)
        );
        assert_eq!(stage1_val["preview_truncated"].as_bool(), Some(true));
        assert_eq!(
            stage1_val["dms_double_mutants_truncated"].as_bool(),
            Some(true)
        );

        for chain_total in [1usize, 4, 16] {
            let mut torture = report.clone();
            let base = torture.chains[0].clone();
            torture.chains.clear();
            for c_idx in 1..=chain_total {
                let mut ch = base.clone();
                ch.chain_id = u32::try_from(c_idx).unwrap();
                ch.header = format!("CHAIN_{c_idx:02}_LONG_HEADER_TORTURE");
                torture.chains.push(ch);
            }
            let mut t_resp =
                McpEvaluateConstructResponse::from_report("test".to_owned(), Some(0), torture);
            let val = compact_evaluate_construct_for_id(&mut t_resp, &json!(c_idx_id(chain_total)))
                .expect("compaction succeeds");
            let frame = ToolEnvelopeMode::TextContentOnly
                .wrap_tool_payload(json!(c_idx_id(chain_total)), &val)
                .unwrap();
            let len = serde_json::to_string(&frame).unwrap().len();
            assert!(
                len < MAX_MCP_RESPONSE_BYTES,
                "{chain_total}-chain torture frame exceeded 16 KiB: {len} B"
            );
        }
    }

    const fn c_idx_id(n: usize) -> usize {
        n + 100
    }

    fn make_d1_7_rescue_base_report() -> ConstructAuditReportDto {
        use pvault_core::types::{ConstructPos1, ConstructSpan1};

        let mut base_report = make_stage2_test_report();
        base_report.chains[0].construct_rescue = Some(ConstructRescueReportDto {
            pross_rescue_mutations: (1..=4u16)
                .map(|i| ProssRescueMutationDto {
                    position_1based: ConstructPos1::new(i * 10).unwrap(),
                    wt_aa: 'V',
                    target_aa: 'E',
                    wt_sap_8a: 1.5,
                    predicted_delta_sap_8a: -1.1,
                    pssm_log2_odds: 1.8,
                    homolog_freq_pct: 65,
                    shannon_entropy_bits: 1.2,
                })
                .collect(),
            serp_patches: Vec::new(),
            rescue_note: Some("PROSS surface solubilization".to_owned()),
        });
        base_report.chains[0]
            .recommended_variants
            .push(SynthesizedConstructVariantDto {
                variant_id: "pross_top3".to_owned(),
                label: "PROSS Top-3".to_owned(),
                rationale: "Solubilize exposed hydrophobic patch".to_owned(),
                crop_span: ConstructSpan1::from_raw_1based(1, 60).unwrap(),
                mature_span: None,
                mutations_applied: vec![
                    mk_var_mut(10, Residue::V, Residue::E),
                    mk_var_mut(20, Residue::V, Residue::E),
                    mk_var_mut(30, Residue::V, Residue::E),
                ],
                mutation_count: 3,
                predicted_delta_sap_8a: -2.5,
                mw_da: 6500.0,
                isoelectric_point: 5.9,
                net_charge_ph74: -6.0,
                gravy: -0.7,
                delta_gravy: -0.2,
                remaining_exposed_free_cys: 0,
                sequence: "ACDEFGHIKLMNPQRSTVWY".to_owned(),
                fasta_snippet: ">pross\nACDEFGHIKLMNPQRSTVWY\n".to_owned(),
            });
        base_report
    }

    #[test]
    fn d1_7_eight_chain_compaction_preserves_warnings_rescue_and_exact_diag_counts() {
        use pvault_core::biophysics::{
            ConstructDiagnosticCategory as Cat, ConstructDiagnosticSeverity as Sev,
        };

        let mut rep8 = make_d1_7_rescue_base_report();
        let template_ch = rep8.chains[0].clone();
        rep8.chains.clear();
        rep8.diagnostics.clear();
        rep8.diagnostics
            .push(ConstructDiagnosticItemDto::for_complex(
                Sev::Error,
                Cat::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                "Compartment conflict across chains.".to_owned(),
            ));
        for c_idx in 1..=8u32 {
            let mut ch = template_ch.clone();
            ch.chain_id = c_idx;
            ch.header = format!("SUBUNIT_{c_idx}");
            rep8.chains.push(ch);
            rep8.diagnostics.push(ConstructDiagnosticItemDto {
                severity: Sev::Warning,
                category: Cat::SurfaceAndDisulfide,
                chain_id: Some(c_idx),
                chain_ids: Vec::new(),
                chain_header: Some(format!("SUBUNIT_{c_idx}")),
                span: None,
                code: AuditDiagnosticCode::ExposedFreeCysteine3d,
                message: format!("Chain {c_idx} has an exposed free cysteine."),
                remediation: Some("Mutate Cys to Ser or Ala.".to_owned()),
                action_kind: None,
                action_payload: None,
            });
            rep8.diagnostics.push(ConstructDiagnosticItemDto {
                severity: Sev::Info,
                category: Cat::EvolutionaryEpistasis,
                chain_id: Some(c_idx),
                chain_ids: Vec::new(),
                chain_header: Some(format!("SUBUNIT_{c_idx}")),
                span: None,
                code: AuditDiagnosticCode::ConservedCladeDivergenceInfo,
                message: "Verbose clade divergence informational note.".to_owned(),
                remediation: None,
                action_kind: None,
                action_payload: None,
            });
        }
        let stage0_diags_8 = rep8.diagnostics.len();
        let mut resp8 = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep8);
        let val8 =
            compact_evaluate_construct_for_id(&mut resp8, &json!(801)).expect("8-chain compaction");
        let frame8 = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(801), &val8)
            .unwrap();
        let bytes8 = serde_json::to_string(&frame8).unwrap().len();
        assert!(
            bytes8 < MAX_MCP_RESPONSE_BYTES,
            "8-chain payload must fit < 16384 B, got {bytes8}"
        );
        let diags8 = val8["diagnostics"].as_array().expect("diagnostics array");
        let err_warn_8 = diags8
            .iter()
            .filter(|d| matches!(d["severity"].as_str(), Some("error" | "warning")))
            .count();
        assert_eq!(
            err_warn_8, 9,
            "8-chain compaction must preserve all 9 Error+Warning diagnostics"
        );
        let retained_8 = diags8.len();
        let truncated_8 =
            usize::try_from(val8["diagnostics_truncated_count"].as_u64().unwrap_or(0))
                .expect("u64 fits");
        assert_eq!(
            retained_8 + truncated_8,
            stage0_diags_8,
            "diagnostics_truncated_count must conserve exact stage0 count"
        );
        // Coherence on 8-chain: Stage 2c drops variants and rescue arrays together (never emitting an
        // empty `{}` construct_rescue shell or fewer pross_rescue_mutations than a retained variant).
        for ch_val in val8["chains"].as_array().expect("chains array") {
            let max_var_muts = ch_val
                .get("recommended_variants")
                .and_then(Value::as_array)
                .map_or(0, |vars| {
                    vars.iter()
                        .filter_map(|v| v["mutations_applied"].as_array().map(Vec::len))
                        .max()
                        .unwrap_or(0)
                });
            if max_var_muts > 0 {
                let pross_len = ch_val["construct_rescue"]["pross_rescue_mutations"]
                    .as_array()
                    .map_or(0, Vec::len);
                assert!(pross_len >= max_var_muts);
            } else if let Some(rescue_obj) =
                ch_val.get("construct_rescue").and_then(Value::as_object)
            {
                assert!(
                    !rescue_obj.is_empty(),
                    "Stage 2c must not emit empty construct_rescue shell: {ch_val}"
                );
            }
        }
    }

    #[test]
    fn d1_7_single_chain_rescue_keeps_pross_mutations_coherent_with_recommended_variant() {
        let mut resp1 = McpEvaluateConstructResponse::from_report(
            "sprot".to_owned(),
            None,
            make_d1_7_rescue_base_report(),
        );
        let val1 =
            compact_evaluate_construct_for_id(&mut resp1, &json!(101)).expect("1-chain compaction");
        assert!(
            val1["chains"][0]["construct_rescue"]["pross_rescue_mutations"]
                .as_array()
                .is_some_and(|m| m.len() >= 3 && m.len() <= 4),
            "1-chain compaction must preserve >=3 (<=4) pross_rescue_mutations coherent with pross_top3: {}",
            val1["chains"][0]["construct_rescue"]
        );
    }

    #[test]
    fn d1_7_sixteen_chain_compaction_fits_under_16kib_and_conserves_diag_counts() {
        let mut rep16 = make_d1_7_rescue_base_report();
        let template16 = rep16.chains[0].clone();
        rep16.chains.clear();
        for c_idx in 1..=16u32 {
            let mut ch = template16.clone();
            ch.chain_id = c_idx;
            ch.header = format!("CHAIN16_{c_idx:02}_HEAVY");
            rep16.chains.push(ch);
        }
        let stage0_diags_16 = rep16.diagnostics.len();
        let mut resp16 = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep16);
        let val16 = compact_evaluate_construct_for_id(&mut resp16, &json!(1601))
            .expect("16-chain compaction");
        let frame16 = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(1601), &val16)
            .unwrap();
        let bytes16 = serde_json::to_string(&frame16).unwrap().len();
        assert!(
            bytes16 < MAX_MCP_RESPONSE_BYTES,
            "16-chain payload must fit < 16384 B, got {bytes16}"
        );
        let retained_16 = val16["diagnostics"].as_array().map_or(0, Vec::len);
        let truncated_16 =
            usize::try_from(val16["diagnostics_truncated_count"].as_u64().unwrap_or(0))
                .expect("u64 fits");
        assert_eq!(retained_16 + truncated_16, stage0_diags_16);
    }

    #[test]
    fn d3_7_projected_domains_zero_byte_omission_and_stage1_stage2b_compaction() {
        let mut rep = make_stage2_test_report();
        // Single-template chain with empty projected_domains must omit key (0 B)
        let mut resp0 =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep.clone());
        let val0 = compact_evaluate_construct_for_id(&mut resp0, &json!(301)).expect("stage 0");
        assert!(
            val0["chains"][0]["surface_audit"]
                .get("projected_domains")
                .is_none()
        );
        assert!(
            val0["chains"][0]["surface_audit"]
                .get("interchain_disulfide_cysteines_count")
                .is_none()
        );

        // Multi-domain chain with 6 projected_domains + 1 interchain disulfide Cys
        let domains: Vec<pvault_audit::ProjectedDomainTemplateDto> = (0..6u16)
            .map(|k| pvault_audit::ProjectedDomainTemplateDto {
                query_span: pvault_core::types::ConstructSpan1::from_raw_1based(
                    k * 10 + 1,
                    (k + 1) * 10,
                )
                .expect("span"),
                template_accession: format!("1DM{k}_A"),
                template_source: Some(pvault_core::types::StructureSource::WwPdb),
                identity_pct: 95,
                mapped_residues: 10,
            })
            .collect();
        if let Some(ref mut surf) = rep.chains[0].surface_audit {
            surf.interchain_disulfide_cysteines_count = 1;
            surf.projected_domains = domains;
        }
        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep);
        let orig_cnt = resp.report.diagnostics.len();
        apply_stage1a_compact_non_critical_skipped(&mut resp, orig_cnt);
        apply_stage1a_shed_pass_diagnostics(&mut resp, orig_cnt);
        apply_stage1b_compact_assemblies_and_secondary(&mut resp, orig_cnt);
        let stage1_val = serde_json::to_value(&resp).expect("stage 1 json");
        assert_eq!(
            stage1_val["chains"][0]["surface_audit"]["projected_domains"]
                .as_array()
                .map(Vec::len),
            Some(4),
            "Stage 1 must truncate single-chain projected_domains to 4"
        );
        assert_eq!(
            stage1_val["chains"][0]["surface_audit"]["interchain_disulfide_cysteines_count"],
            1
        );

        apply_stage2b_trim_verbose_chain_substructs(&mut resp);
        let stage2b_val = serde_json::to_value(&resp).expect("stage 2b json");
        assert!(
            stage2b_val["chains"][0]["surface_audit"]
                .get("projected_domains")
                .is_none(),
            "Stage 2b must clear projected_domains before dropping Warning/Error diagnostics"
        );
    }

    fn make_wave1c_variant(
        id: &str,
        label: &str,
        muts: &[VariantMutationDto],
    ) -> SynthesizedConstructVariantDto {
        SynthesizedConstructVariantDto {
            variant_id: id.to_owned(),
            label: label.to_owned(),
            rationale: format!("Synthesized variant {id} for solubilization."),
            crop_span: pvault_core::types::ConstructSpan1::from_raw_1based(16, 60).unwrap(),
            mature_span: None,
            mutations_applied: muts.to_vec(),
            mutation_count: u16::try_from(muts.len()).unwrap(),
            predicted_delta_sap_8a: -1.5,
            mw_da: 6500.0,
            isoelectric_point: 5.9,
            net_charge_ph74: -5.0,
            gravy: -0.6,
            delta_gravy: -0.1,
            remaining_exposed_free_cys: 0,
            sequence: "ACDEFGHIKLMNPQRSTVWY".to_owned(),
            fasta_snippet: format!(">{id}\nACDEFGHIKLMNPQRSTVWY\n"),
        }
    }

    fn make_shared_pdb_assembly(pdb_id: &str, n_chains: u32) -> SharedPdbAssemblyDto {
        SharedPdbAssemblyDto {
            pdb_id: pdb_id.to_owned(),
            subunit_mappings: (1..=n_chains)
                .map(|cid| PdbSubunitMappingDto {
                    query_chain_id: cid,
                    pdb_chain: format!("C{cid}"),
                    template_accession: format!("{pdb_id}_C{cid}"),
                    pct_id_1d: 88,
                    cov_query: 91,
                    tm_score: 0.92,
                })
                .collect(),
            max_pct_id_1d: 88,
            max_cov_query: 91,
            max_tm_score: 0.92,
        }
    }

    fn make_wave1c_4chain_homotetramer_report() -> ConstructAuditReportDto {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;
        use pvault_core::types::ConstructPos1;

        let mut report = make_stage2_test_report();
        report.novelty_status = ConstructNoveltyStatus::HomologComplexKnown;
        report.shared_pdb_assemblies = vec![
            make_shared_pdb_assembly("2F8A", 4),
            make_shared_pdb_assembly("1GP1", 4),
        ];
        if let Some(ref mut surf) = report.chains[0].surface_audit {
            surf.template_accession = Some("2F8A_A".to_owned());
            surf.template_source = Some(pvault_core::types::StructureSource::WwPdb);
        }
        report.chains[0].construct_rescue = Some(ConstructRescueReportDto {
            pross_rescue_mutations: (1..=8u16)
                .map(|i| ProssRescueMutationDto {
                    position_1based: ConstructPos1::new(i * 5).unwrap(),
                    wt_aa: 'V',
                    target_aa: 'E',
                    wt_sap_8a: 1.6,
                    predicted_delta_sap_8a: -1.1,
                    pssm_log2_odds: 1.7,
                    homolog_freq_pct: 62,
                    shannon_entropy_bits: 1.3,
                })
                .collect(),
            serp_patches: Vec::new(),
            rescue_note: Some("PROSS surface solubilization".to_owned()),
        });
        report.chains[0].recommended_variants = vec![
            make_wave1c_variant("core_crop", "Soluble Core Crop", &[]),
            make_wave1c_variant(
                "pross_conservative",
                "PROSS Conservative",
                &[
                    mk_var_mut(5, Residue::V, Residue::E),
                    mk_var_mut(10, Residue::V, Residue::E),
                    mk_var_mut(15, Residue::V, Residue::E),
                ],
            ),
            make_wave1c_variant(
                "pross_aggressive",
                "PROSS Aggressive",
                &[
                    mk_var_mut(5, Residue::V, Residue::E),
                    mk_var_mut(10, Residue::V, Residue::E),
                    mk_var_mut(15, Residue::V, Residue::E),
                    mk_var_mut(20, Residue::V, Residue::E),
                    mk_var_mut(25, Residue::V, Residue::E),
                    mk_var_mut(30, Residue::V, Residue::E),
                    mk_var_mut(35, Residue::V, Residue::E),
                    mk_var_mut(40, Residue::V, Residue::E),
                ],
            ),
        ];
        let base_rep = report.chains[0].clone();
        for cid in 2..=4u32 {
            let mut dup = base_rep.clone();
            dup.chain_id = cid;
            dup.header = format!("GPX1_SUBUNIT_{cid}");
            dup.identical_to_chain_id = Some(1);
            report.chains.push(dup);
        }
        report.diagnostics = vec![
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::InputValidation,
                AuditDiagnosticCode::SelenocysteineUgaStopRisk,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::ExposedFreeCysteine3d,
            ),
            mk_compaction_diag(
                None,
                Sev::Skipped,
                Cat::MultimerCoEvolution,
                AuditDiagnosticCode::HomomerCoevolutionSkipped,
            ),
        ];
        report.post_crop_diagnostics = vec![mk_compaction_diag(
            Some(1),
            Sev::Pass,
            Cat::SurfaceAndDisulfide,
            AuditDiagnosticCode::Surface3dAndCysPass,
        )];
        report.warning_count = 2;
        report.skipped_count = 1;
        report
    }

    #[test]
    fn wave1c_4chain_homotetramer_preserves_pross_conservative_warnings_and_compact_pdb() {
        let report = make_wave1c_4chain_homotetramer_report();
        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, report);
        let val =
            compact_evaluate_construct_for_id(&mut resp, &json!(401)).expect("compact 4-chain");
        let frame = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(401), &val)
            .unwrap();
        let bytes = serde_json::to_string(&frame).unwrap().len();
        assert!(
            bytes < MAX_MCP_RESPONSE_BYTES,
            "4-chain frame {bytes} >= 16384 B"
        );

        let vars = val["chains"][0]["recommended_variants"]
            .as_array()
            .expect("recommended_variants");
        assert!(
            vars.iter()
                .any(|v| v["variant_id"].as_str() == Some("pross_conservative")),
            "pross_conservative must survive 4-chain compaction: {vars:?}"
        );
        assert!(
            vars.iter()
                .any(|v| v["variant_id"].as_str() == Some("pross_aggressive")),
            "pross_aggressive must survive 4-chain compaction: {vars:?}"
        );
        let pross_len = val["chains"][0]["construct_rescue"]["pross_rescue_mutations"]
            .as_array()
            .map_or(0, Vec::len);
        assert_eq!(
            pross_len, 8,
            "pross_rescue_mutations must stay coherent with 8-mut pross_aggressive"
        );

        let diags = val["diagnostics"].as_array().expect("diagnostics");
        let warns: Vec<_> = diags
            .iter()
            .filter(|d| d["severity"].as_str() == Some("warning"))
            .collect();
        assert_eq!(warns.len(), 2);
        assert!(
            warns
                .iter()
                .all(|w| w.get("remediation").and_then(Value::as_str).is_some())
        );
        assert!(diags.iter().all(|d| d.get("construct_state").is_none()));
        assert_eq!(
            val["chains"][0]["surface_audit"]["template_accession"],
            "2F8A_A"
        );
        assert_eq!(
            val["chains"][0]["surface_audit"]["template_source"],
            "pdb100"
        );
        assert!(
            !val["shared_pdb_assemblies"]
                .as_array()
                .expect("assemblies")
                .is_empty(),
            "shared_pdb_assemblies must remain non-empty under HomologComplexKnown"
        );
    }

    #[test]
    fn wave1c_16chain_multimer_preserves_all_16_warnings_remediations_and_top1_compact_pdb() {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut rep16 = make_d1_7_rescue_base_report();
        rep16.novelty_status = ConstructNoveltyStatus::HomologComplexKnown;
        rep16.shared_pdb_assemblies = vec![
            make_shared_pdb_assembly("8BIK", 16),
            make_shared_pdb_assembly("7XYZ", 16),
            make_shared_pdb_assembly("6ABC", 16),
        ];
        let template_ch = rep16.chains[0].clone();
        rep16.chains.clear();
        rep16.diagnostics.clear();
        for c_idx in 1..=16u32 {
            let mut ch = template_ch.clone();
            ch.chain_id = c_idx;
            ch.header = format!("SUBUNIT_{c_idx:02}_COMPLEX");
            rep16.chains.push(ch);
            rep16.diagnostics.push(mk_compaction_diag(
                Some(c_idx),
                Sev::Warning,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::ExposedFreeCysteine3d,
            ));
            rep16.diagnostics.push(mk_compaction_diag(
                Some(c_idx),
                Sev::Info,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::ConservedCladeDivergenceInfo,
            ));
            rep16.post_crop_diagnostics.push(mk_compaction_diag(
                Some(c_idx),
                Sev::Pass,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::Surface3dAndCysPass,
            ));
        }
        rep16.warning_count = 16;
        rep16.info_count = 16;

        let mut resp16 = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep16);
        let val16 = compact_evaluate_construct_for_id(&mut resp16, &json!(1616))
            .expect("16-chain compaction");
        let frame16 = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(1616), &val16)
            .unwrap();
        let bytes16 = serde_json::to_string(&frame16).unwrap().len();
        assert!(
            bytes16 < MAX_MCP_RESPONSE_BYTES,
            "16-chain frame must stay strictly < 16384 B, got {bytes16}"
        );
        // post_crop_diagnostics shed first
        assert!(
            val16.get("post_crop_diagnostics").is_none(),
            "post_crop_diagnostics must be shed first under compaction"
        );
        // ALL 16 warnings + concise remediations preserved!
        let diags16 = val16["diagnostics"].as_array().expect("diagnostics");
        let warns16: Vec<_> = diags16
            .iter()
            .filter(|d| d["severity"].as_str() == Some("warning"))
            .collect();
        assert_eq!(
            warns16.len(),
            16,
            "All 16 warnings must survive 16-chain compaction: {diags16:?}"
        );
        assert!(
            warns16.iter().all(|w| w
                .get("remediation")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())),
            "All 16 warnings must retain concise remediation: {warns16:?}"
        );
        // Top-1 compact shared_pdb_assemblies preserved with subunit_mappings stripped
        let asms = val16["shared_pdb_assemblies"]
            .as_array()
            .expect("shared_pdb_assemblies");
        assert!(
            !asms.is_empty(),
            "shared_pdb_assemblies must NEVER be emptied to [] under HomologComplexKnown"
        );
        assert_eq!(asms[0]["pdb_id"].as_str(), Some("8BIK"));
        assert!(asms[0].get("subunit_mappings").is_none());
        assert_eq!(asms[0]["max_pct_id_1d"].as_u64(), Some(88));
        assert_eq!(asms[0]["max_cov_query"].as_u64(), Some(91));
    }

    fn make_wave1c_skipped_parity_report() -> ConstructAuditReportDto {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut report = make_stage2_test_report();
        report.diagnostics = vec![
            mk_compaction_diag(
                Some(1),
                Sev::Error,
                Cat::TopologyAndIntent,
                AuditDiagnosticCode::TmInCytosolic,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::BufferAndIsoelectric,
                AuditDiagnosticCode::IsoelectricCrashPh74,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::CleavageAndTermini,
                AuditDiagnosticCode::MissingInitiatorMet,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::Surface3dSkipped,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::CladeConservationSkipped,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::EpistasisFitnessSkipped,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::ShortPeptideHomologySkipped,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::ProssRescueSkipped,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::BufferAndIsoelectric,
                AuditDiagnosticCode::SecretedNglycSkipped,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Pass,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::Surface3dAndCysPass,
            ),
        ];
        report.post_crop_diagnostics = vec![mk_compaction_diag(
            Some(1),
            Sev::Warning,
            Cat::CleavageAndTermini,
            AuditDiagnosticCode::NDegronHalfLifeRisk,
        )];
        report.error_count = 1;
        report.warning_count = 1;
        report.info_count = 1;
        report.skipped_count = 6;
        report.pass_count = 1;
        report
    }

    #[test]
    fn wave1c_stage0_count_parity_zero_construct_state_and_stage1a_skipped_retention() {
        use ConstructDiagnosticSeverity as Sev;

        let report = make_wave1c_skipped_parity_report();
        let mut resp0 =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, report.clone());
        let val0 = compact_evaluate_construct_for_id(&mut resp0, &json!(501)).expect("stage 0");
        let diags0 = val0["diagnostics"].as_array().expect("diagnostics");
        let post0 = val0["post_crop_diagnostics"]
            .as_array()
            .expect("post_crop_diagnostics");
        assert_eq!(diags0.len(), 10);
        assert_eq!(post0.len(), 1);
        assert!(val0.get("skipped_codes").is_none());
        assert_eq!(val0["warning_count"].as_u64(), Some(1));
        assert!(diags0.iter().all(|d| d.get("construct_state").is_none()));
        assert!(post0.iter().all(|d| d.get("construct_state").is_none()));

        let mut resp1 = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, report);
        let orig_cnt = resp1.report.diagnostics.len();
        apply_stage1a_compact_non_critical_skipped(&mut resp1, orig_cnt);
        assert!(resp1.report.post_crop_diagnostics.is_empty());
        assert_eq!(
            resp1.report.skipped_codes,
            vec![
                AuditDiagnosticCode::ProssRescueSkipped,
                AuditDiagnosticCode::SecretedNglycSkipped,
            ]
        );
        for critical in [
            AuditDiagnosticCode::Surface3dSkipped,
            AuditDiagnosticCode::CladeConservationSkipped,
            AuditDiagnosticCode::EpistasisFitnessSkipped,
            AuditDiagnosticCode::ShortPeptideHomologySkipped,
        ] {
            assert!(
                resp1.report.diagnostics.iter().any(|d| d.code == critical),
                "Stage 1a-i must retain critical Skipped abstention {}",
                critical.as_str()
            );
        }
        assert!(
            resp1
                .report
                .diagnostics
                .iter()
                .any(|d| d.severity == Sev::Pass)
        );
        assert!(resp1.report.chains[0].cleavage_profile.is_some());
        assert!(resp1.report.chains[0].boundary_cap_audit.is_some());
        assert_eq!(
            resp1.report.diagnostics.len()
                + usize::from(resp1.report.diagnostics_truncated_count.unwrap_or(0)),
            orig_cnt
        );

        apply_stage1a_shed_pass_diagnostics(&mut resp1, orig_cnt);
        assert!(
            !resp1
                .report
                .diagnostics
                .iter()
                .any(|d| d.severity == Sev::Pass)
        );
        assert!(
            resp1
                .report
                .diagnostics
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::CladeConservationSkipped)
        );
        assert_eq!(
            resp1.report.diagnostics.len()
                + usize::from(resp1.report.diagnostics_truncated_count.unwrap_or(0)),
            orig_cnt
        );
    }

    fn make_wave1c_two_chain_complex_report() -> ConstructAuditReportDto {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut report = make_stage2_test_report();
        let mut c2 = report.chains[0].clone();
        c2.chain_id = 2;
        c2.header = "INS_B".to_owned();
        report.chains[0].header = "INS_A".to_owned();
        report.chains.push(c2);
        report.shared_pdb_assemblies = vec![SharedPdbAssemblyDto {
            pdb_id: "1BEN".to_owned(),
            subunit_mappings: vec![
                PdbSubunitMappingDto {
                    query_chain_id: 1,
                    pdb_chain: "A".to_owned(),
                    template_accession: "1BEN_A".to_owned(),
                    pct_id_1d: 100,
                    cov_query: 100,
                    tm_score: 0.92,
                },
                PdbSubunitMappingDto {
                    query_chain_id: 2,
                    pdb_chain: "B".to_owned(),
                    template_accession: "1BEN_B".to_owned(),
                    pct_id_1d: 100,
                    cov_query: 100,
                    tm_score: 0.94,
                },
            ],
            max_pct_id_1d: 100,
            max_cov_query: 100,
            max_tm_score: 0.94,
        }];
        report.diagnostics = vec![
            mk_compaction_diag(
                Some(1),
                Sev::Pass,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::Surface3dAndCysPass,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Skipped,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::Surface3dSkipped,
            ),
        ];
        for cid in [1u32, 2u32] {
            for code in [
                AuditDiagnosticCode::ProssRescueSkipped,
                AuditDiagnosticCode::SecretedNglycSkipped,
                AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped,
                AuditDiagnosticCode::NDegronSkipped,
                AuditDiagnosticCode::InterDomainLinkerSkipped,
                AuditDiagnosticCode::SerpRescueSkipped,
            ] {
                let mut d =
                    mk_compaction_diag(Some(cid), Sev::Skipped, Cat::EvolutionaryEpistasis, code);
                d.message = format!(
                    "Verbose non-critical boilerplate opt-out diagnostic {} for chain {cid} with extensive explanatory prose.",
                    code.as_str()
                );
                report.diagnostics.push(d);
            }
        }
        report
    }

    #[test]
    fn wave1c_two_chain_complex_stage1a_i_compacts_skipped_codes_preserving_pass_and_substructs() {
        let report = make_wave1c_two_chain_complex_report();
        let orig_cnt = report.diagnostics.len();
        let mut resp =
            McpEvaluateConstructResponse::from_report("sprot2503".to_owned(), None, report);
        let mut stage0_probe = resp.clone();
        apply_stage0_wire_hygiene(&mut stage0_probe);
        let stage0_len = serde_json::to_string(
            &ToolEnvelopeMode::TextContentOnly
                .wrap_tool_payload(
                    json!(77),
                    &to_normalized_construct_value(&stage0_probe).expect("stage0 val"),
                )
                .expect("wrap"),
        )
        .expect("ser")
        .len();
        let budget = stage0_len.saturating_sub(400);
        let val =
            compact_evaluate_construct_with_limit(&mut resp, &json!(77), budget).expect("compact");
        let codes: Vec<&str> = val["skipped_codes"]
            .as_array()
            .expect("skipped_codes array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(codes.contains(&"PROSS_RESCUE_SKIPPED"));
        assert!(codes.contains(&"SECRETED_NGLYC_SKIPPED"));
        assert!(!codes.contains(&"SURFACE_3D_SKIPPED"));
        let diags = val["diagnostics"].as_array().expect("diagnostics");
        assert!(
            diags
                .iter()
                .any(|d| d["code"].as_str() == Some("SURFACE_3D_SKIPPED"))
        );
        assert!(
            diags
                .iter()
                .any(|d| d["code"].as_str() == Some("SURFACE_3D_AND_CYS_PASS"))
        );
        assert!(val["chains"][0].get("cleavage_profile").is_some());
        assert!(val["chains"][0].get("boundary_cap_audit").is_some());
        assert_eq!(
            val["shared_pdb_assemblies"][0]["subunit_mappings"]
                .as_array()
                .map(Vec::len),
            Some(2),
            "subunit_mappings must survive Stage 1a-i compaction"
        );
        assert_eq!(
            diags.len()
                + usize::try_from(val["diagnostics_truncated_count"].as_u64().unwrap_or(0))
                    .unwrap_or(0),
            orig_cnt
        );
    }

    #[test]
    fn wave5a_omits_empty_construct_rescue_shells_at_stage0_and_stage1b() {
        let mut rep = make_stage2_test_report();
        // Stage 0: empty construct_rescue (no mutations, no SERp patches, no/blank rescue_note)
        for note in [None, Some(String::new()), Some("   ".to_owned())] {
            rep.chains[0].construct_rescue = Some(ConstructRescueReportDto {
                pross_rescue_mutations: Vec::new(),
                serp_patches: Vec::new(),
                rescue_note: note,
            });
            let mut resp =
                McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep.clone());
            assert!(resp.report.chains[0].construct_rescue.is_none());
            let val = compact_evaluate_construct_for_id(&mut resp, &json!(51)).expect("stage 0");
            assert!(
                val["chains"][0].get("construct_rescue").is_none(),
                "Stage 0 must never emit empty construct_rescue shell: {val}"
            );
        }

        // Stage 1b: note-only construct_rescue becomes empty when Stage 1b clears rescue_note -> omitted!
        rep.chains[0].construct_rescue = Some(ConstructRescueReportDto {
            pross_rescue_mutations: Vec::new(),
            serp_patches: Vec::new(),
            rescue_note: Some("No PROSS mutations needed".to_owned()),
        });
        let mut resp1b = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep);
        assert!(resp1b.report.chains[0].construct_rescue.is_some());
        apply_stage1b_compact_assemblies_and_secondary(&mut resp1b, 0);
        assert!(
            resp1b.report.chains[0].construct_rescue.is_none(),
            "Stage 1b must drop construct_rescue once rescue_note is cleared and arrays are empty"
        );
        let val1b = serde_json::to_value(&resp1b).expect("serialize stage 1b");
        assert!(val1b["chains"][0].get("construct_rescue").is_none());
    }

    fn make_wave5a_wave4_codes_test_report() -> ConstructAuditReportDto {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut rep = make_stage2_test_report();
        if let Some(ref mut surf) = rep.chains[0].surface_audit {
            surf.template_accession = Some("1N8Z_A".to_owned());
            surf.template_source = Some(pvault_core::types::StructureSource::WwPdb);
            surf.template_coverage_pct = Some(84);
        }
        if let Some(ref mut ep) = rep.chains[0].epistasis {
            ep.coordinate_frame = pvault_core::epistasis::EpistasisCoordinateFrame::Construct;
            ep.top_couplings
                .push(pvault_core::epistasis::ColumnEpistasisCoupling {
                    col_i: pvault_core::epistasis::EpistasisColIndex::from_construct_pos1(
                        pvault_core::types::ConstructPos1::new(12).unwrap(),
                    ),
                    col_j: pvault_core::epistasis::EpistasisColIndex::from_construct_pos1(
                        pvault_core::types::ConstructPos1::new(45).unwrap(),
                    ),
                    raw_mi_bits: 0.48,
                    mi_apc_bits: 0.31,
                    distance_angstroms: Some(6.4),
                });
        }
        rep.diagnostics = vec![
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::EvolutionaryFitnessDestabilizing,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::TruncatedGlobularDomain,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::ChemicalLiability,
                AuditDiagnosticCode::PolyGlnAmyloidRisk,
            ),
            mk_compaction_diag(
                None,
                Sev::Warning,
                Cat::EvolutionaryEpistasis,
                AuditDiagnosticCode::BatchHeterogeneousFamiliesWarn,
            ),
        ];
        rep.post_crop_diagnostics = vec![
            mk_compaction_diag(
                Some(1),
                Sev::Pass,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::Surface3dAndCysPass,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Warning,
                Cat::CleavageAndTermini,
                AuditDiagnosticCode::NeoNtermPyroglutamate,
            ),
            mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::BufferAndIsoelectric,
                AuditDiagnosticCode::IsoelectricCrashPh74,
            ),
        ];
        rep.warning_count = 4;
        rep
    }

    #[test]
    fn wave5a_post_crop_summary_and_wave4_fields_and_codes_survive_compaction() {
        let rep = make_wave5a_wave4_codes_test_report();
        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), Some(0), rep);
        let orig_cnt = resp.report.diagnostics.len();
        apply_stage1a_compact_non_critical_skipped(&mut resp, orig_cnt);
        let summary = resp
            .report
            .post_crop_summary
            .as_ref()
            .expect("post_crop_summary populated on Stage 1a shed");
        assert_eq!(summary.omitted_count, 3);
        assert_eq!(summary.status, ConstructPreFlightStatus::Warning);
        assert_eq!(summary.error_count, 0);
        assert_eq!(summary.warning_count, 1);
        assert_eq!(
            summary.non_pass_codes,
            vec![
                AuditDiagnosticCode::NeoNtermPyroglutamate,
                AuditDiagnosticCode::IsoelectricCrashPh74,
            ]
        );

        let val1 = serde_json::to_value(&resp).expect("serialize stage 1a");
        assert_eq!(
            val1["chains"][0]["surface_audit"]["template_coverage_pct"],
            84
        );
        assert_eq!(
            val1["chains"][0]["epistasis"]["coordinate_frame"],
            "construct"
        );
        assert_eq!(val1["post_crop_summary"]["omitted_count"], 3);
        assert_eq!(val1["post_crop_summary"]["status"], "warning");

        // All 4 Wave 4 Warning codes must remain pinned across Stage 1b / 2a / 2b
        apply_stage1b_compact_assemblies_and_secondary(&mut resp, orig_cnt);
        apply_stage2a_trim_skipped_and_info(&mut resp, orig_cnt);
        apply_stage2a_ii_drop_chain_info_and_skipped(&mut resp, orig_cnt);
        apply_stage2b_trim_verbose_chain_substructs(&mut resp);
        for code in [
            AuditDiagnosticCode::EvolutionaryFitnessDestabilizing,
            AuditDiagnosticCode::TruncatedGlobularDomain,
            AuditDiagnosticCode::PolyGlnAmyloidRisk,
            AuditDiagnosticCode::BatchHeterogeneousFamiliesWarn,
        ] {
            assert!(
                resp.report.diagnostics.iter().any(|d| d.code == code),
                "Wave 4 warning {} must remain pinned through compaction",
                code.as_str()
            );
        }
        assert_eq!(
            resp.report.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_coverage_pct),
            Some(84),
            "Stage 2b must preserve surface_audit.template_coverage_pct"
        );
    }

    #[test]
    fn wave5a_16chain_homomer_and_heterooligomer_collapse_duplicates_preserving_stoichiometry() {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        // 1. 16-chain hetero-oligomer: 4 unique subunits x 4 copies each (= 16 chains)
        let mut rep = make_d1_7_rescue_base_report();
        let tpl = rep.chains[0].clone();
        rep.chains.clear();
        rep.diagnostics.clear();
        for u in 0..4u32 {
            let rep_id = u * 4 + 1;
            for copy in 0..4u32 {
                let cid = rep_id + copy;
                let mut ch = tpl.clone();
                ch.chain_id = cid;
                ch.header = format!("SUBUNIT_U{u}_C{cid}");
                ch.identical_to_chain_id = (copy > 0).then_some(rep_id);
                rep.chains.push(ch);
            }
            rep.diagnostics.push(mk_compaction_diag(
                Some(rep_id),
                Sev::Warning,
                Cat::SurfaceAndDisulfide,
                AuditDiagnosticCode::ExposedFreeCysteine3d,
            ));
        }
        // Add verbose Info diagnostics to trigger compaction beyond Stage 1b
        for i in 0..12u32 {
            let mut d = mk_compaction_diag(
                Some(1),
                Sev::Info,
                Cat::ChemicalLiability,
                AuditDiagnosticCode::CofactorSubstrateNote,
            );
            d.message = format!("Verbose info diagnostic #{i} for 4x4 compaction test.");
            rep.diagnostics.push(d);
        }
        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep);
        let val = compact_evaluate_construct_for_id(&mut resp, &json!(1644))
            .expect("16-chain 4x4 hetero-oligomer compaction");
        let frame = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(1644), &val)
            .unwrap();
        assert!(serde_json::to_string(&frame).unwrap().len() < MAX_MCP_RESPONSE_BYTES);
        assert_eq!(val["chain_count"].as_u64(), Some(16));
        let chains = val["chains"].as_array().expect("chains array");
        assert_eq!(
            chains.len(),
            4,
            "All 4 unique subunits must survive with duplicates collapsed: {chains:?}"
        );
        for (u, ch) in chains.iter().enumerate() {
            let rep_id = u64::try_from(u).unwrap() * 4 + 1;
            assert_eq!(ch["chain_id"].as_u64(), Some(rep_id));
            let dup_ids: Vec<u64> = ch["identical_chain_ids"]
                .as_array()
                .expect("identical_chain_ids")
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            assert_eq!(dup_ids, vec![rep_id + 1, rep_id + 2, rep_id + 3]);
        }

        // 2. Fail-safe on malformed/dangling identical_to_chain_id (missing rep_id 99 & self-loop)
        let mut bad_rep = make_stage2_test_report();
        let mut dangling = bad_rep.chains[0].clone();
        dangling.chain_id = 2;
        dangling.identical_to_chain_id = Some(99);
        let mut self_loop = bad_rep.chains[0].clone();
        self_loop.chain_id = 3;
        self_loop.identical_to_chain_id = Some(3);
        bad_rep.chains.push(dangling);
        bad_rep.chains.push(self_loop);
        let mut bad_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, bad_rep);
        assert!(
            !apply_stage2a_iii_collapse_duplicate_homomer_chains(&mut bad_resp),
            "Malformed dangling/self-loop duplicates must not be collapsed"
        );
        assert_eq!(bad_resp.report.chains.len(), 3);
    }

    #[test]
    fn wave5a_stage3b_heteromer_compaction_preserves_self_attributing_complex_chain_ids() {
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut rep = make_d1_7_rescue_base_report();
        let tpl = rep.chains[0].clone();
        rep.chains.clear();
        rep.diagnostics.clear();
        for c_idx in 1..=24u32 {
            let mut ch = tpl.clone();
            ch.chain_id = c_idx;
            ch.header = format!("HETERO_UNIQUE_SUBUNIT_{c_idx:02}_LONG_COMPLEX_HEADER");
            if c_idx > 16 {
                ch.status = ConstructPreFlightStatus::Pass;
            }
            rep.chains.push(ch);
            if c_idx <= 16 {
                for (code, cat) in [
                    (
                        AuditDiagnosticCode::ExposedFreeCysteine3d,
                        Cat::SurfaceAndDisulfide,
                    ),
                    (
                        AuditDiagnosticCode::IsoelectricCrashPh74,
                        Cat::BufferAndIsoelectric,
                    ),
                    (
                        AuditDiagnosticCode::LongDisorderedSegment,
                        Cat::TopologyAndIntent,
                    ),
                ] {
                    let mut d = mk_compaction_diag(Some(c_idx), Sev::Warning, cat, code);
                    d.message = format!(
                        "Chain #{c_idx} exhibits actionable wet-lab developability hazard {} requiring pre-expression remediation.",
                        code.as_str()
                    );
                    d.remediation = Some("Apply recommended solubility or buffer remediation protocol prior to expression.".to_owned());
                    rep.diagnostics.push(d);
                }
            }
        }
        let compartment_msg = "Compartment mismatch across chains (intracellular: chains #1, #2, #3, #4, #5, #6, #7, #8 (+2 more) vs. secreted/extracellular: chains #11, #12, #13, #14, #15, #16); verify biological co-localization.";
        let buffer_msg = "No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50 (10/16 subunit(s) crash at pH 7.40: chains #1, #2, #3, #4, #5, #6, #7, #8 (+2 more); min simultaneous crashes = 2).";
        rep.compartment_conflict = true;
        rep.compartment_summary = compartment_msg.to_owned();
        rep.diagnostics.insert(
            0,
            ConstructDiagnosticItemDto::for_complex(
                Sev::Error,
                Cat::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                compartment_msg.to_owned(),
            ),
        );
        rep.diagnostics.insert(
            1,
            ConstructDiagnosticItemDto::for_complex(
                Sev::Warning,
                Cat::BufferAndIsoelectric,
                AuditDiagnosticCode::ComplexBufferPhConflict,
                buffer_msg.to_owned(),
            ),
        );

        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep);
        let val = compact_evaluate_construct_for_id(&mut resp, &json!(1699))
            .expect("16-chain unique heteromer compaction");
        let frame = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(1699), &val)
            .unwrap();
        assert!(serde_json::to_string(&frame).unwrap().len() < MAX_MCP_RESPONSE_BYTES);
        assert_eq!(val["chain_count"].as_u64(), Some(24));
        assert!(
            val["chains"].as_array().expect("chains").len() < 24,
            "Unique 24-chain heteromer must exercise Stage 3b/4 chain truncation"
        );
        let diags = val["diagnostics"].as_array().expect("diagnostics");
        let comp_diag = diags
            .iter()
            .find(|d| d["code"].as_str() == Some("MULTIMER_COMPARTMENT_CONFLICT"))
            .expect("MULTIMER_COMPARTMENT_CONFLICT preserved");
        assert!(
            comp_diag["message"]
                .as_str()
                .expect("msg")
                .contains("chains #11, #12, #13, #14, #15, #16"),
            "MULTIMER_COMPARTMENT_CONFLICT must retain offending secreted chain IDs after Stage 3b/4: {}",
            comp_diag["message"]
        );
        let buf_diag = diags
            .iter()
            .find(|d| d["code"].as_str() == Some("COMPLEX_BUFFER_PH_CONFLICT"))
            .expect("COMPLEX_BUFFER_PH_CONFLICT preserved");
        assert!(
            buf_diag["message"]
                .as_str()
                .expect("msg")
                .contains("chains #1, #2, #3, #4, #5, #6, #7, #8 (+2 more)"),
            "COMPLEX_BUFFER_PH_CONFLICT must retain offending chain IDs after Stage 3b/4: {}",
            buf_diag["message"]
        );
    }

    fn build_inv_seam_7_16chain_report() -> ConstructAuditReportDto {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_audit::{CofactorAnnotationDto, CofactorClass, CofactorProvenance};
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut rep = make_d1_7_rescue_base_report();
        let tpl = rep.chains[0].clone();
        rep.chains.clear();
        for c_idx in 1..=16u32 {
            let mut ch = tpl.clone();
            ch.chain_id = c_idx;
            ch.header = format!("COMP_SUBUNIT_{c_idx:02}_LONG_COMPLEX_HEADER_FOR_STAGE3B");
            ch.status = match c_idx {
                5 | 14 | 15 => ConstructPreFlightStatus::Pass,
                _ => ConstructPreFlightStatus::Warning,
            };
            if c_idx == 15 {
                ch.identical_to_chain_id = Some(14);
            }
            rep.chains.push(ch);
        }
        let mk_cof = |label: &str, cids: Vec<u32>| CofactorAnnotationDto {
            label: label.to_owned(),
            cofactor_class: CofactorClass::ProstheticMetalOrRedox,
            provenance: CofactorProvenance::PdbHolo,
            verified_3d: true,
            chain_ids: cids,
            binding_span: None,
        };
        rep.cofactors = vec![
            mk_cof("Zn2+ (zinc)", vec![1]),
            mk_cof("Mg2+ (magnesium)", vec![2]),
            mk_cof("[4Fe-4S] iron-sulfur cluster", vec![5]),
        ];
        rep.diagnostics = vec![
            ConstructDiagnosticItemDto::for_complex(
                Sev::Warning,
                Cat::BufferAndIsoelectric,
                Code::ComplexBufferPhConflict,
                "No contiguous >= 0.40 pH co-lysis window (chains #3, #4, #16 crash at pH 7.40)."
                    .to_owned(),
            )
            .with_chain_ids(vec![3, 4, 16]),
            ConstructDiagnosticItemDto::for_complex(
                Sev::Warning,
                Cat::ChemicalLiability,
                Code::FeSClusterO2LabileWarn,
                "O2-labile [4Fe-4S] cluster requires anaerobic handling.".to_owned(),
            ),
            ConstructDiagnosticItemDto::for_complex(
                Sev::Warning,
                Cat::MultimerCoEvolution,
                Code::ParalogousSubunitCompetition,
                "Paralogous subunit competition on chain #15.".to_owned(),
            )
            .with_chain_ids(vec![15]),
        ];
        rep
    }

    #[test]
    fn inv_seam_7_stage0_3b_4_compaction_preserves_referenced_cofactor_buffer_and_homomer_chains() {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;
        let mut rep = build_inv_seam_7_16chain_report();
        // Add bulky Info rows so compaction enters Stage 3b under a tight 10 KiB cap
        for i in 0..20u32 {
            let mut d = mk_compaction_diag(
                Some((i % 12) + 1),
                Sev::Info,
                Cat::ChemicalLiability,
                Code::CofactorSubstrateNote,
            );
            d.message = format!("Verbose info noise #{i} forcing Stage 3b chain compaction.");
            rep.diagnostics.push(d);
        }

        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep);
        // Verify Stage 0 caches ONLY warning-bearing O2-labile Fe-S cofactor chain IDs (#5),
        // never benign Zn2+ (#1) or Mg2+ (#2).
        assert_eq!(
            collect_stage0_warning_cofactor_chain_ids(&resp.report),
            BTreeSet::from([5u32]),
            "Stage 0 must cache strictly warning-bearing Fe-S cofactor chain_ids"
        );
        // Tight budget forces Stage 2a-i/2a-iii/3b chain compaction past max_chains=8 down to
        // pinned_floor (5 unique slots covering chains {3,4,5,14(+15),16}), evicting benign #1/#2.
        let val = compact_evaluate_construct_with_limit(&mut resp, &json!(707), 5_800)
            .expect("Stage-0/3b compaction succeeds");
        let frame = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(707), &val)
            .unwrap();
        let bytes = serde_json::to_string(&frame).unwrap().len();
        assert!(
            bytes < 5_800,
            "Expected compacted frame < 5800 B, got {bytes}"
        );

        let chains = val["chains"].as_array().expect("chains array");
        assert!(
            chains.len() < 15,
            "Stage 3b must drop unreferenced chains when over budget: len={}",
            chains.len()
        );
        let retained_ids: BTreeSet<u32> = chains
            .iter()
            .flat_map(|ch| {
                let mut ids = Vec::new();
                if let Some(cid) = ch["chain_id"].as_u64() {
                    ids.push(u32::try_from(cid).unwrap());
                }
                if let Some(dups) = ch.get("identical_chain_ids").and_then(Value::as_array) {
                    for d in dups {
                        if let Some(did) = d.as_u64() {
                            ids.push(u32::try_from(did).unwrap());
                        }
                    }
                }
                ids
            })
            .collect();
        for required in [3u32, 4, 5, 14, 15, 16] {
            assert!(
                retained_ids.contains(&required),
                "INV-SEAM-7: referenced chain #{required} must NOT be evicted by unreferenced Warning chains! retained={retained_ids:?}"
            );
        }
        assert!(
            !retained_ids.contains(&1) && !retained_ids.contains(&2),
            "Benign Zn2+/Mg2+ cofactors must NOT over-pin unreferenced chains #1/#2 into pinned_floor: retained={retained_ids:?}"
        );
    }

    #[test]
    fn inv_seam_7_stage4_compacts_diagnostics_before_truncating_pinned_chains() {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;
        let mut rep = make_d1_7_rescue_base_report();
        let tpl = rep.chains[0].clone();
        rep.chains.clear();
        rep.cofactors.clear();
        rep.diagnostics.clear();
        rep.status = ConstructPreFlightStatus::Warning;
        rep.novelty_status = ConstructNoveltyStatus::NovelComplex;
        // 10 distinct pinned chains (each referenced by 3 verbose Warning diagnostics = 30 total)
        for cid in 1..=10u32 {
            let mut ch = tpl.clone();
            ch.chain_id = cid;
            ch.header = format!("PINNED_{cid:02}");
            ch.status = ConstructPreFlightStatus::Warning;
            rep.chains.push(ch);
            for k in 0..3u32 {
                let mut d = mk_compaction_diag(
                    Some(cid),
                    Sev::Warning,
                    Cat::BufferAndIsoelectric,
                    Code::IsoelectricCrashPh74,
                );
                d.message = format!(
                    "Chain #{cid} verbose warning #{k}: isoelectric crash near physiological pH 7.40 requiring buffer shift."
                );
                d.remediation = Some(format!(
                    "Shift buffer pH away from pI for chain #{cid} diagnostic #{k}."
                ));
                rep.diagnostics.push(d);
            }
        }
        let mut resp = McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, rep);
        // Tight budget where 10 pinned chains + 30 diagnostics force Stage 4, while 10 pinned
        // chains + compacted diagnostics (<= 16 or <= 8) fit without dropping any pinned chain.
        let val = compact_evaluate_construct_with_limit(&mut resp, &json!(708), 9_000)
            .expect("Stage-4 compaction succeeds");
        let frame = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(708), &val)
            .unwrap();
        let bytes = serde_json::to_string(&frame).unwrap().len();
        assert!(
            bytes < 9_000,
            "Compacted payload must stay < 9000 B, got {bytes}"
        );
        let chains = val["chains"].as_array().expect("chains array");
        assert_eq!(
            chains.len(),
            10,
            "INV-SEAM-7: Stage 4 MUST compact diagnostics BEFORE truncating any of the 10 pinned chains! got {} chains, {} diagnostics",
            chains.len(),
            val["diagnostics"].as_array().map_or(0, Vec::len)
        );
        let diags = val["diagnostics"].as_array().expect("diagnostics array");
        assert!(
            diags.len() <= 16,
            "Stage 4 must have compacted the 30 diagnostics (got {})",
            diags.len()
        );
    }

    fn make_wave2a_egfr_crop_report() -> ConstructAuditReportDto {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut report = make_stage2_test_report();
        let crop = report.chains[0].soluble_core_crop.as_mut().expect("crop");
        crop.crop_applied = true;
        crop.rationale = vec![
            "Excised N-terminal signal peptide (1..24) and transmembrane anchor (646..668) to isolate soluble ectodomain.".to_owned(),
            "Secondary heuristic note.".to_owned(),
        ];
        report.chains[0].putative_nglyc_positions = (1..=11u16)
            .map(|i| pvault_core::types::ConstructPos1::new(i * 30).expect("pos"))
            .collect();
        report.post_crop_diagnostics = vec![
            ConstructDiagnosticItemDto::for_chain(
                &report.chains[0],
                Sev::Pass,
                Cat::SurfaceAndDisulfide,
                None,
                Code::Surface3dAndCysPass,
                "Post-crop soluble core span validated.".to_owned(),
            ),
            ConstructDiagnosticItemDto::for_chain(
                &report.chains[0],
                Sev::Warning,
                Cat::BufferAndIsoelectric,
                None,
                Code::IsoelectricCrashPh74,
                "Post-crop pI 7.31 falls inside physiological precipitation zone (6.9-7.9). Shift buffer to EPPS pH 8.5.".to_owned(),
            ),
            ConstructDiagnosticItemDto::for_chain(
                &report.chains[0],
                Sev::Error,
                Cat::CleavageAndTermini,
                None,
                Code::MissingInitiatorMet,
                "Cropped span starts at Ser66 without initiator Met. Prepend initiator Met or cleave tag.".to_owned(),
            ),
        ];
        report
    }

    #[test]
    fn wave2a_egfr_nglyc_total_count_crop_rationale_and_post_crop_warning_notes() {
        let report = make_wave2a_egfr_crop_report();

        // 1. Untruncated Stage 0: putative_nglyc_total_count omitted, charge_curve_ph55_95 stripped
        let mut resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), Some(0), report);
        let stage0_val = compact_evaluate_construct_for_id(&mut resp.clone(), &json!(201)).unwrap();
        assert_eq!(
            stage0_val["chains"][0]["putative_nglyc_positions"]
                .as_array()
                .map(Vec::len),
            Some(11)
        );
        assert!(
            stage0_val["chains"][0]
                .get("putative_nglyc_total_count")
                .is_none(),
            "putative_nglyc_total_count must be omitted when untruncated"
        );
        assert!(
            stage0_val["chains"][0]["buffer_audit"]
                .get("charge_curve_ph55_95")
                .is_none(),
            "Stage 0 must strip charge_curve_ph55_95 by default"
        );

        // 2. Stage 1a + 1b: post_crop_summary.warning_notes populated (Error before Warning),
        //    putative_nglyc_positions 11->8 with putative_nglyc_total_count == 11,
        //    and soluble_core_crop.rationale retained (>= 1 non-empty entry).
        let orig_cnt = resp.report.diagnostics.len();
        apply_stage0_wire_hygiene(&mut resp);
        apply_stage1a_compact_non_critical_skipped(&mut resp, orig_cnt);
        apply_stage1b_compact_assemblies_and_secondary(&mut resp, orig_cnt);
        let stage1b_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            stage1b_val["chains"][0]["putative_nglyc_positions"]
                .as_array()
                .map(Vec::len),
            Some(8)
        );
        assert_eq!(
            stage1b_val["chains"][0]["putative_nglyc_total_count"].as_u64(),
            Some(11)
        );
        let rationale = stage1b_val["chains"][0]["soluble_core_crop"]["rationale"]
            .as_array()
            .expect("rationale array");
        assert_eq!(
            rationale.len(),
            1,
            "crop_applied=true must retain primary rationale"
        );
        assert!(
            rationale[0]
                .as_str()
                .unwrap_or_default()
                .contains("signal peptide")
        );
        let notes = stage1b_val["post_crop_summary"]["warning_notes"]
            .as_array()
            .expect("warning_notes present when post_crop has Error/Warning");
        assert_eq!(notes.len(), 2);
        assert!(
            notes[0]
                .as_str()
                .unwrap_or_default()
                .contains("MISSING_INITIATOR_MET"),
            "Error note must sort ahead of Warning note: {notes:?}"
        );
        assert!(
            notes[1]
                .as_str()
                .unwrap_or_default()
                .contains("ISOELECTRIC_CRASH_PH74"),
            "Warning note must surface ISOELECTRIC_CRASH_PH74 reason: {notes:?}"
        );

        // 3. Stage 2b clears putative_nglyc_positions while keeping putative_nglyc_total_count == 11
        apply_stage2b_trim_verbose_chain_substructs(&mut resp);
        let stage2b_val = serde_json::to_value(&resp).unwrap();
        assert!(
            stage2b_val["chains"][0]
                .get("putative_nglyc_positions")
                .is_none()
        );
        assert_eq!(
            stage2b_val["chains"][0]["putative_nglyc_total_count"].as_u64(),
            Some(11)
        );
        assert!(
            stage2b_val["post_crop_summary"]["warning_notes"]
                .as_array()
                .is_some_and(|n| n.len() == 2),
            "post_crop_summary.warning_notes must survive Stages 1-3"
        );
    }

    #[test]
    fn wave2a_untruncated_nglyc_omits_total_count() {
        let mut small_nglyc_rep = make_stage2_test_report();
        small_nglyc_rep.chains[0].putative_nglyc_positions = (1..=5u16)
            .map(|i| pvault_core::types::ConstructPos1::new(i * 10).expect("pos"))
            .collect();
        let mut small_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), Some(0), small_nglyc_rep);
        apply_stage1b_compact_assemblies_and_secondary(&mut small_resp, 0);
        let small_val = serde_json::to_value(&small_resp).unwrap();
        assert_eq!(
            small_val["chains"][0]["putative_nglyc_positions"]
                .as_array()
                .map(Vec::len),
            Some(5)
        );
        assert!(
            small_val["chains"][0]
                .get("putative_nglyc_total_count")
                .is_none()
        );
    }

    #[test]
    fn wave2a_compartment_summary_clause_complete_across_stage2a_homomer_collapse_and_stage2c() {
        // 1. Monomer
        let mut mono = make_stage2_test_report();
        mono.compartment_summary =
            "Monomer target (inter-chain pairing and compartment cross-check not applicable)."
                .to_owned();
        let mut mono_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, mono);
        apply_stage2a_trim_skipped_and_info(&mut mono_resp, 0);
        assert_eq!(
            mono_resp.report.compartment_summary,
            "Monomer (inter-chain pairing N/A)."
        );
        assert!(!mono_resp.report.compartment_summary.ends_with("..."));

        // 2. Homo-oligomer (6 identical copies): identical structured summary BEFORE (Stage 2a)
        //    and AFTER (Stage 2a-iii collapse -> Stage 2c) duplicate collapse!
        let mut homo = make_stage2_test_report();
        let tpl = homo.chains[0].clone();
        for copy_id in 2..=6u32 {
            let mut dup = tpl.clone();
            dup.chain_id = copy_id;
            dup.identical_to_chain_id = Some(1);
            homo.chains.push(dup);
        }
        homo.compartment_summary = "Homo-oligomer (6 identical copies; cross-family taxonomic/operon co-evolution pairing not applicable).".to_owned();
        let mut homo_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, homo);
        apply_stage2a_trim_skipped_and_info(&mut homo_resp, 0);
        assert_eq!(
            homo_resp.report.compartment_summary,
            "Homo-oligomer (6 copies; pairing N/A)."
        );
        assert!(apply_stage2a_iii_collapse_duplicate_homomer_chains(
            &mut homo_resp
        ));
        assert_eq!(homo_resp.chain_count, Some(6));
        assert_eq!(homo_resp.report.chains.len(), 1);
        // Simulate long summary entering Stage 2c AFTER Stage 2a-iii collapse
        homo_resp.report.compartment_summary = "Homo-oligomer (6 identical copies; single subunit localization: cytoplasm, nucleus, membrane).".to_owned();
        apply_stage2c_clear_optional_chain_blocks(&mut homo_resp);
        assert_eq!(
            homo_resp.report.compartment_summary,
            "Homo-oligomer (6 copies; pairing N/A)."
        );
        assert!(!homo_resp.report.compartment_summary.ends_with("..."));

        // 3. Paired heteromer (2 unique subunits x 2 copies = 4 total chains)
        let mut paired = make_stage2_test_report();
        let mut ch2 = paired.chains[0].clone();
        ch2.chain_id = 2;
        paired.chains.push(ch2);
        paired.paired_species_count = 142;
        paired.operon_pair_count = 12;
        paired.compartment_summary = "142 species-paired ortholog rows across 2 unique subunit families (4 total chains; 12 operon-proximal pairs, rank delta <= 10).".to_owned();
        let mut paired_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, paired);
        apply_stage2a_trim_skipped_and_info(&mut paired_resp, 0);
        assert_eq!(
            paired_resp.report.compartment_summary,
            "142 paired species (12 operon pairs)."
        );
        assert!(!paired_resp.report.compartment_summary.ends_with("..."));

        // 4. Zero-paired heteromer (4 chains)
        let mut zero_het = make_stage2_test_report();
        for cid in 2..=4u32 {
            let mut ch = zero_het.chains[0].clone();
            ch.chain_id = cid;
            zero_het.chains.push(ch);
        }
        zero_het.compartment_summary = "0 shared species found across 2 unique subunit families (4 total chains) in taxonomic pairing index (sprot2503); unique subunits may not co-evolve.".to_owned();
        let mut zero_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, zero_het);
        apply_stage2a_trim_skipped_and_info(&mut zero_resp, 0);
        assert_eq!(
            zero_resp.report.compartment_summary,
            "0 paired species across 4 chains."
        );
        assert!(!zero_resp.report.compartment_summary.ends_with("..."));

        // 5. Compartment conflict drops advisory suffix without mid-word "..." slicing
        let mut conflict = make_stage2_test_report();
        conflict.compartment_conflict = true;
        conflict.compartment_summary = "Compartment mismatch across chains (intracellular: chains #1, #2, #3, #4, #5, #6, #7, #8 (+2 more) vs. secreted/extracellular: chains #11, #12, #13, #14, #15, #16); verify biological co-localization.".to_owned();
        let mut conf_resp =
            McpEvaluateConstructResponse::from_report("sprot".to_owned(), None, conflict);
        apply_stage2a_trim_skipped_and_info(&mut conf_resp, 0);
        assert!(
            conf_resp
                .report
                .compartment_summary
                .contains("chains #11, #12, #13, #14, #15, #16"),
            "Conflict offending chain IDs must be preserved"
        );
        assert!(!conf_resp.report.compartment_summary.ends_with("..."));
    }

    #[test]
    fn wave2a_16chain_complex_with_post_crop_notes_and_nglyc_fits_16kib_inv_5_1() {
        use AuditDiagnosticCode as Code;
        use ConstructDiagnosticSeverity as Sev;
        use pvault_core::biophysics::ConstructDiagnosticCategory as Cat;

        let mut rep = make_d1_7_rescue_base_report();
        let tpl = rep.chains[0].clone();
        rep.chains.clear();
        for cid in 1..=16u32 {
            let mut ch = tpl.clone();
            ch.chain_id = cid;
            ch.header = format!("COMPLEX16_SUBUNIT_{cid:02}");
            ch.putative_nglyc_positions = (1..=11u16)
                .map(|k| pvault_core::types::ConstructPos1::new(k * 20).expect("pos"))
                .collect();
            let crop = ch.soluble_core_crop.as_mut().expect("crop");
            crop.crop_applied = true;
            crop.rationale = vec!["Excised hydrophobic N-terminal TM anchor.".to_owned()];
            rep.chains.push(ch);
        }
        rep.post_crop_diagnostics = vec![ConstructDiagnosticItemDto::for_chain(
            &rep.chains[0],
            Sev::Warning,
            Cat::BufferAndIsoelectric,
            None,
            Code::IsoelectricCrashPh74,
            "Post-crop pI 7.35 triggers precipitation zone crash at pH 7.4.".to_owned(),
        )];

        let mut resp = McpEvaluateConstructResponse::from_report("uniref30".to_owned(), None, rep);
        let val = compact_evaluate_construct_for_id(&mut resp, &json!(1601))
            .expect("16-chain complex compaction succeeds");
        let frame = ToolEnvelopeMode::TextContentOnly
            .wrap_tool_payload(json!(1601), &val)
            .unwrap();
        let wire_bytes = serde_json::to_string(&frame).unwrap().len();
        assert!(
            wire_bytes < MAX_MCP_RESPONSE_BYTES,
            "16-chain MCP frame ({wire_bytes} B) must stay strictly < {MAX_MCP_RESPONSE_BYTES} B (INV-5.1)"
        );
        assert!(
            !val["compartment_summary"]
                .as_str()
                .unwrap_or_default()
                .ends_with("...")
        );

        // Extreme Stage-4 pressure sheds post_crop_summary.warning_notes as last resort
        let mut stage4_resp = McpEvaluateConstructResponse::from_report(
            "uniref30".to_owned(),
            None,
            make_wave2a_egfr_crop_report(),
        );
        let stage4_val = compact_evaluate_construct_with_limit(&mut stage4_resp, &json!(1602), 850)
            .expect("Stage-4 extreme budget succeeds");
        assert!(
            stage4_val
                .get("post_crop_summary")
                .and_then(|s| s.get("warning_notes"))
                .is_none(),
            "Stage-4 extreme pressure must shed post_crop_summary.warning_notes as last resort"
        );
    }
}
