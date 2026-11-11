//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, & Stage-5 PDB Novelty
//! (`pvault_query::service::audit::multimer_novelty`).

use super::super::VaultService;
use super::super::colabfold::{hit_raw_accession_source, normalize_colabfold_template_id};
use super::dto::{
    ChainViabilityDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus, SharedPdbAssemblyDto,
};
use crate::colabfold::{MultimerPairingSummary, SynthesizedPairedMsa};
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::collections::BTreeMap;

pub(super) struct PdbNoveltyEvaluation {
    pub(super) novelty_status: ConstructNoveltyStatus,
    pub(super) novelty_note: String,
    pub(super) shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
}

pub(super) struct ComplexPairingEvaluation {
    pub(super) compartment_conflict: bool,
    pub(super) compartment_summary: String,
    pub(super) paired_species_count: usize,
    pub(super) operon_pair_count: usize,
}

fn emit_monomer_pairing_skipped(
    chains: &[ChainViabilityDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    if let Some(first) = chains.first() {
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: ConstructDiagnosticCategory::MultimerCoEvolution,
            chain_index: Some(first.chain_index),
            chain_header: Some(first.header.clone()),
            span_1based: None,
            code: "MULTIMER_PAIRING_SKIPPED".to_owned(),
            message: "Single-chain monomer construct; inter-chain taxonomic species pairing, operon proximity, and compartment co-localization checks skipped.".to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
        });
    }
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary:
            "Monomer target (inter-chain pairing and compartment cross-check not applicable)."
                .to_owned(),
        paired_species_count: 0,
        operon_pair_count: 0,
    }
}

fn emit_multimer_pairing_and_compartment_outcome(
    chains: &[ChainViabilityDto],
    summary: MultimerPairingSummary,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if has_multimer_compartment_conflict(chains) {
        let msg = "Compartment mismatch across chains (intracellular cytoplasm/nucleus vs. secreted/extracellular); verify biological co-localization.".to_owned();
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Error,
            category: ConstructDiagnosticCategory::MultimerCoEvolution,
            chain_index: None,
            chain_header: None,
            span_1based: None,
            code: "MULTIMER_COMPARTMENT_CONFLICT".to_owned(),
            message: msg.clone(),
            remediation: Some(
                "Verify that all chains co-localize in the same subcellular compartment or crop extracellular chains to interacting cytosolic domains.".to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
        return ComplexPairingEvaluation {
            compartment_conflict: true,
            compartment_summary: msg,
            paired_species_count,
            operon_pair_count,
        };
    }
    if paired_species_count == 0 {
        let msg = if chains.len() >= 3
            && summary.max_subset_chains_paired >= 2
            && usize::from(summary.max_subset_chains_paired) < chains.len()
        {
            format!(
                "0 shared species found across all {} chains in taxonomic pairing index (up to {}/{} chains share a common species); full complex may not co-evolve in a single organism or 1+ subunits have narrow clade coverage.",
                chains.len(),
                summary.max_subset_chains_paired,
                chains.len()
            )
        } else {
            "0 shared species found across chains in taxonomic pairing index; chains may not co-evolve in the same organism.".to_owned()
        };
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::MultimerCoEvolution,
            chain_index: None,
            chain_header: None,
            span_1based: None,
            code: "MULTIMER_ZERO_PAIRED_SPECIES".to_owned(),
            message: msg.clone(),
            remediation: Some(
                "Verify that chains form a biological complex in a shared taxon or audit against a wider taxonomic vault (e.g., UniRef30).".to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
        return ComplexPairingEvaluation {
            compartment_conflict: false,
            compartment_summary: msg,
            paired_species_count: 0,
            operon_pair_count: 0,
        };
    }
    let msg = format!(
        "{paired_species_count} species-paired ortholog rows ({operon_pair_count} operon-proximal pairs, rank delta <= 10)."
    );
    diagnostics.push(ConstructDiagnosticItemDto {
        severity: ConstructDiagnosticSeverity::Pass,
        category: ConstructDiagnosticCategory::MultimerCoEvolution,
        chain_index: None,
        chain_header: None,
        span_1based: None,
        code: "MULTIMER_SPECIES_PAIRING".to_owned(),
        message: msg.clone(),
        remediation: None,
        action_kind: None,
        action_payload: None,
    });
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary: msg,
        paired_species_count,
        operon_pair_count,
    }
}

fn has_multimer_compartment_conflict(chains: &[ChainViabilityDto]) -> bool {
    let has_intracellular = chains.iter().any(|c| {
        c.compartment_hints.iter().any(|loc| {
            let l = loc.to_ascii_lowercase();
            l.contains("cytoplasm") || l.contains("cytosol") || l.contains("nucleus")
        })
    });
    let has_extracellular = chains.iter().any(|c| {
        c.compartment_hints.iter().any(|loc| {
            let l = loc.to_ascii_lowercase();
            l.contains("secreted") || l.contains("extracellular") || l.contains("periplasm")
        })
    });
    has_intracellular && has_extracellular
}

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn evaluate_complex_pairing_and_compartments(
        &self,
        chains: &[ChainViabilityDto],
        paired_msa: Option<&SynthesizedPairedMsa>,
        precomputed_paired_counts: Option<MultimerPairingSummary>,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> ComplexPairingEvaluation {
        if chains.len() <= 1 {
            return emit_monomer_pairing_skipped(chains, diagnostics);
        }
        let summary = precomputed_paired_counts.unwrap_or_else(|| {
            let (paired_species_count, operon_pair_count) =
                self.count_paired_and_operon_rows(paired_msa);
            let total_chains = u8::try_from(chains.len()).unwrap_or(u8::MAX);
            MultimerPairingSummary {
                paired_species_count,
                operon_pair_count,
                max_subset_chains_paired: if paired_species_count > 0 {
                    total_chains
                } else {
                    0
                },
                total_chains,
            }
        });
        emit_multimer_pairing_and_compartment_outcome(chains, summary, diagnostics)
    }

    fn count_paired_and_operon_rows(
        &self,
        paired_msa: Option<&SynthesizedPairedMsa>,
    ) -> (usize, usize) {
        let Some(p) = paired_msa else {
            return (0, 0);
        };
        let meta = self.reader.metadata();
        let operon_cnt = p
            .rows
            .iter()
            .filter(|row| {
                row.member_seq_ids.len() >= 2
                    && row.member_seq_ids.windows(2).all(|w| {
                        let acc_a = meta.get_accession(w[0]).ok();
                        let acc_b = meta.get_accession(w[1]).ok();
                        let ra = crate::colabfold::resolve_operon_numeric_id(
                            meta.accession_rank(w[0]),
                            acc_a.as_deref().unwrap_or(""),
                        )
                        .unwrap_or_else(|| u64::from(w[0].get()));
                        let rb = crate::colabfold::resolve_operon_numeric_id(
                            meta.accession_rank(w[1]),
                            acc_b.as_deref().unwrap_or(""),
                        )
                        .unwrap_or_else(|| u64::from(w[1].get()));
                        ra.abs_diff(rb) <= 10 || w[0].get().abs_diff(w[1].get()) <= 10
                    })
            })
            .count();
        (p.rows.len(), operon_cnt)
    }

    pub(super) fn collect_complex_cofactors(
        chains: &[ChainViabilityDto],
        has_verified_3d_cofactor: bool,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> Vec<String> {
        let mut all_cofactors = Vec::new();
        for c in chains {
            for cf in &c.cofactor_hints {
                if !all_cofactors.contains(cf) {
                    all_cofactors.push(cf.clone());
                }
            }
        }
        if !all_cofactors.is_empty() {
            let message = if has_verified_3d_cofactor {
                format!(
                    "Structurally coordinated cofactor(s) verified: {}.",
                    all_cofactors.join(", ")
                )
            } else {
                format!(
                    "Putative sequence/3D cofactor motif candidate(s): {} (not yet verified by bound 3D ligand coordinates).",
                    all_cofactors.join(", ")
                )
            };
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Pass,
                category: ConstructDiagnosticCategory::ChemicalLiability,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "COFACTOR_SUPPLEMENTATION_HINT".to_owned(),
                message,
                remediation: Some(
                    "Supplement expression media and lysis/purification buffers with required metal ions or prosthetic cofactors.".to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
        }
        all_cofactors
    }

    pub(super) fn evaluate_stage5_pdb_novelty(
        num_chains: usize,
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
    ) -> PdbNoveltyEvaluation {
        if num_chains <= 1 {
            return Self::evaluate_monomer_pdb_novelty(
                per_chain_hits.first().map_or(&[], Vec::as_slice),
            );
        }
        let mut by_stem: BTreeMap<String, SharedPdbAssemblyDto> = BTreeMap::new();
        for (chain_idx, hits) in per_chain_hits.iter().enumerate() {
            for hit in hits {
                let stem =
                    normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
                if stem.len() != 4 {
                    continue;
                }
                let entry = by_stem
                    .entry(stem.to_ascii_uppercase())
                    .or_insert_with_key(|pdb_id| SharedPdbAssemblyDto {
                        pdb_id: pdb_id.clone(),
                        matched_chains: Vec::new(),
                        template_accessions: Vec::new(),
                        max_pct_id_1d: 0,
                        max_cov_query: 0,
                        max_tm_score: 0.0,
                    });
                if !entry.matched_chains.contains(&chain_idx) {
                    entry.matched_chains.push(chain_idx);
                }
                if !entry.template_accessions.contains(&hit.accession) {
                    entry.template_accessions.push(hit.accession.clone());
                }
                entry.max_pct_id_1d = entry.max_pct_id_1d.max(hit.pct_id_1d);
                entry.max_cov_query = entry.max_cov_query.max(hit.cov_query);
                entry.max_tm_score = entry.max_tm_score.max(hit.tm_score);
            }
        }
        let mut shared: Vec<SharedPdbAssemblyDto> = by_stem
            .into_values()
            .filter(|a| a.matched_chains.len() >= 2)
            .collect();
        shared.sort_by(|a, b| {
            b.matched_chains
                .len()
                .cmp(&a.matched_chains.len())
                .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
                .then_with(|| b.max_cov_query.cmp(&a.max_cov_query))
                .then_with(|| b.max_tm_score.total_cmp(&a.max_tm_score))
        });
        shared.truncate(8);

        if let Some(top) = shared.first() {
            if top.matched_chains.len() == num_chains
                && top.max_pct_id_1d >= 70
                && top.max_cov_query >= 80
            {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::AlreadySolved,
                    novelty_note: format!(
                        "Experimental PDB co-complex {} already spans all {} chains at {}% max sequence identity ({}% query coverage).",
                        top.pdb_id, num_chains, top.max_pct_id_1d, top.max_cov_query
                    ),
                    shared_pdb_assemblies: shared,
                }
            } else {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
                    novelty_note: format!(
                        "{} homologous multi-chain PDB complex(es) found (top: {} spanning {}/{} chains at {}% max identity, {}% query coverage).",
                        shared.len(),
                        top.pdb_id,
                        top.matched_chains.len(),
                        num_chains,
                        top.max_pct_id_1d,
                        top.max_cov_query
                    ),
                    shared_pdb_assemblies: shared,
                }
            }
        } else {
            PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelComplex,
                novelty_note:
                    "No shared experimental PDB assembly spans multiple query chains (novel quaternary interface candidate)."
                        .to_owned(),
                shared_pdb_assemblies: shared,
            }
        }
    }

    fn evaluate_monomer_pdb_novelty(hits: &[P3dStructuralSearchHitDto]) -> PdbNoveltyEvaluation {
        let mut assemblies = Vec::new();
        for hit in hits {
            let stem = normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let pdb_id = stem.to_ascii_uppercase();
            if assemblies
                .iter()
                .any(|a: &SharedPdbAssemblyDto| a.pdb_id == pdb_id)
            {
                continue;
            }
            assemblies.push(SharedPdbAssemblyDto {
                pdb_id,
                matched_chains: vec![0],
                template_accessions: vec![hit.accession.clone()],
                max_pct_id_1d: hit.pct_id_1d,
                max_cov_query: hit.cov_query,
                max_tm_score: hit.tm_score,
            });
            if assemblies.len() >= 3 {
                break;
            }
        }
        if let Some(top) = assemblies.first() {
            if top.max_pct_id_1d >= 85 && top.max_cov_query >= 80 {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::AlreadySolved,
                    novelty_note: format!(
                        "Experimental PDB structure {} already covers monomer at {}% sequence identity ({}% query coverage).",
                        top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                    ),
                    shared_pdb_assemblies: assemblies,
                }
            } else if top.max_pct_id_1d >= 85 {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
                    novelty_note: format!(
                        "Experimental PDB template {} covers partial domain ({}% query coverage at {}% sequence identity; unmodeled domains/regions remain novel).",
                        top.pdb_id, top.max_cov_query, top.max_pct_id_1d
                    ),
                    shared_pdb_assemblies: assemblies,
                }
            } else {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
                    novelty_note: format!(
                        "Homologous experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                        top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                    ),
                    shared_pdb_assemblies: assemblies,
                }
            }
        } else {
            PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelMonomer,
                novelty_note: "No close experimental PDB template found in .p3d structure vault."
                    .to_owned(),
                shared_pdb_assemblies: assemblies,
            }
        }
    }
}
