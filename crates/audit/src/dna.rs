//! Construct Audit DNA Translation & Codon-Optimization Orchestration (`pvault_audit::dna`).
//!
//! Pure Stage-3 DNA synthesis & compaction module with zero wire diagnostic construction
//! (`INV-DNA-CODON-OPT-1`, `INV-AUDIT-WRITEONLY-SINK-1`); unresolved synthesis hazards are emitted
//! solely via `crate::diagnostics::dna::emit_dna_synthesis_hazard_diagnostics`.

use crate::chain_eval::frames::PreparedChainState;
use crate::dto::{ChainViabilityDto, ConstructAuditQuery};
use crate::fasta_input::ChainDnaTranslationRecord;
use pvault_core::dna::{
    DnaCodonHost, DnaInputMode, DnaOptimizationResultDto, DnaOptimizeConfig, DnaOptimizeInput,
    DnaTranslationMetadataDto, RestrictionSiteSpec, optimize_coding_dna,
};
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
/// Returns `None` with zero allocations when `translations` is empty and `query.emit_dna` is
/// `false`. Accepts pre-resolved `avoid_enzymes` from Stage-0 validation so enzyme resolution
/// never runs twice.
pub(crate) fn build_construct_dna_report(
    query: &ConstructAuditQuery<'_>,
    prepared: &[PreparedChainState],
    report_chains: &[ChainViabilityDto],
    translations: &[ChainDnaTranslationRecord],
    avoid_enzymes: &[RestrictionSiteSpec],
) -> Option<ConstructDnaReportDto> {
    let emit_dna = query.emit_dna.is_enabled();
    if !emit_dna && translations.is_empty() {
        return None;
    }

    let explicit_codon_host = query.host.map(DnaCodonHost::from_host);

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
        } else if let Some(host) = explicit_codon_host {
            if let Some(prep) = prepared.get(idx) {
                if let Some((_, valid)) = prep.as_valid() {
                    let orig_cds = translation
                        .as_ref()
                        .and_then(|t| t.original_cds_dna.as_deref());
                    match optimize_coding_dna(&DnaOptimizeInput {
                        protein_residues: &valid.expressed_chain.residues,
                        original_cds_dna: orig_cds,
                        wt_protein_residues: None,
                        config: DnaOptimizeConfig {
                            host,
                            avoid_enzymes: avoid_enzymes.to_vec(),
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
            }
        } else {
            (
                None,
                Some(
                    "specify an explicit expression host ('e_coli', 'mammalian', 'insect', or 'yeast') for codon optimization."
                        .to_owned(),
                ),
            )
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
        return None;
    }

    Some(ConstructDnaReportDto {
        input_mode: query.dna_input_mode,
        chains: out_chains,
        dna_resource_uri: None,
    })
}

/// Compacts a [`ConstructDnaReportDto`] in-place for [`crate::dto::AuditDetailLevel::Summary`]
/// responses (`RW-14`, `INV-W1B-6`), clearing bulky raw coding DNA strings (`original_cds_dna`,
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
