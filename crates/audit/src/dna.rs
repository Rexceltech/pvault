//! Construct Audit DNA Translation & Codon-Optimization Orchestration (`pvault_audit::dna`).
//!
//! Wires `pvault_core::dna` into `ConstructAuditReportDto` with `0 ns` / `0 B` overhead when
//! `dna_input_mode == DnaInputMode::Off && !emit_dna` (`INV-DNA-CODON-OPT-1`).

use crate::chain_eval::ChainAuditExecutionMode;
use crate::chain_eval::frames::PreparedChain;
use crate::dto::{ChainViabilityDto, ConstructAuditQuery};
use crate::fasta_input::ChainDnaTranslationRecord;
use pvault_core::dna::{
    DnaCodonHost, DnaInputMode, DnaOptimizationResultDto, DnaOptimizeConfig, DnaOptimizeInput,
    DnaTranslationMetadataDto, optimize_coding_dna, resolve_avoid_enzymes,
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
