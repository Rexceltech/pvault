//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, & Stage-5 PDB Novelty
//! (`pvault_query::service::audit::multimer_novelty`).

use super::super::VaultService;
use super::super::colabfold::{
    hit_raw_accession_source, normalize_colabfold_template_id, split_colabfold_template_and_chain,
};
use super::dto::{
    ChainViabilityDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus, SharedPdbAssemblyDto,
};
use crate::colabfold::{MultimerPairingSummary, ParsedFastaChain, SynthesizedPairedMsa};
use pvault_core::biophysics::{
    ComplexPhWindowEvaluation, ComplexSubunitTitrationInput, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, evaluate_complex_colysis_ph_window,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::collections::{BTreeMap, BTreeSet};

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
        let has_partial_subset = summary.max_subset_chains_paired >= 2;
        let msg = if chains.len() >= 3
            && has_partial_subset
            && usize::from(summary.max_subset_chains_paired) < chains.len()
        {
            format!(
                "0 shared species found across all {} chains in taxonomic pairing index (up to {}/{} chains share a common species); audit against a wider taxonomic vault (e.g., UniRef30) for full N-way pairing.",
                chains.len(),
                summary.max_subset_chains_paired,
                chains.len()
            )
        } else {
            "0 shared species found across chains in taxonomic pairing index; chains may not co-evolve in the same organism.".to_owned()
        };
        let severity = if has_partial_subset {
            ConstructDiagnosticSeverity::Info
        } else {
            ConstructDiagnosticSeverity::Warning
        };
        diagnostics.push(ConstructDiagnosticItemDto {
            severity,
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
        if all_cofactors.is_empty() {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Pass,
                category: ConstructDiagnosticCategory::ChemicalLiability,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "APO_NO_COFACTOR_PASS".to_owned(),
                message: "0 prosthetic metal or organic cofactor motifs detected across construct chain(s) (apo-compatible).".to_owned(),
                remediation: None,
                action_kind: None,
                action_payload: None,
            });
            return all_cofactors;
        }
        if all_cofactors.iter().any(|cf| is_o2_labile_fes_hint(cf)) {
            diagnostics.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Warning,
                category: ConstructDiagnosticCategory::ChemicalLiability,
                chain_index: None,
                chain_header: None,
                span_1based: None,
                code: "FE_S_CLUSTER_O2_LABILE_WARN".to_owned(),
                message: format!(
                    "O2-labile iron-sulfur / Radical SAM cofactor motif(s) detected: {}.",
                    all_cofactors.join(", ")
                ),
                remediation: Some(
                    "Supplement expression media with Fe2+/S2- (ferric ammonium citrate + L-cysteine), co-express isc/suf Fe-S assembly operons, and purify under reducing/anaerobic conditions (never use oxidizing SHuffle/Origami strains).".to_owned(),
                ),
                action_kind: None,
                action_payload: None,
            });
            return all_cofactors;
        }
        let message = if has_verified_3d_cofactor {
            format!(
                "Structurally coordinated cofactor(s) verified: {}.",
                all_cofactors.join(", ")
            )
        } else {
            format!(
                "Cofactor / metal-binding motif candidate(s) detected: {}.",
                all_cofactors.join(", ")
            )
        };
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Info,
            category: ConstructDiagnosticCategory::ChemicalLiability,
            chain_index: None,
            chain_header: None,
            span_1based: None,
            code: "COFACTOR_SUPPLEMENTATION_HINT".to_owned(),
            message,
            remediation: Some(
                "Supplement expression media and lysis/purification buffers with required metal ions or prosthetic cofactors (omit EDTA for metalloproteins).".to_owned(),
            ),
            action_kind: None,
            action_payload: None,
        });
        all_cofactors
    }

    pub(super) fn evaluate_complex_colysis_ph_diagnostics(
        parsed_chains: &[ParsedFastaChain],
        chains: &[ChainViabilityDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        if chains.len() < 2 || parsed_chains.len() < chains.len() {
            return;
        }
        let mut subunits = Vec::with_capacity(chains.len());
        for (pc, dto) in parsed_chains.iter().zip(chains.iter()) {
            let cp = &dto.cleavage_profile;
            let s0 = usize::from(cp.mature_start_1based.saturating_sub(1)).min(pc.residues.len());
            let e0 = usize::from(cp.mature_end_1based)
                .min(pc.residues.len())
                .max(s0);
            let mature_slice = pc
                .residues
                .get(s0..e0)
                .filter(|s| !s.is_empty())
                .unwrap_or(&pc.residues);
            subunits.push(ComplexSubunitTitrationInput::from_mature_residues(
                dto.chain_index,
                mature_slice,
                dto.buffer_audit.isoelectric_point_3d,
            ));
        }
        let (message, remediation) = match evaluate_complex_colysis_ph_window(&subunits) {
            ComplexPhWindowEvaluation::AllSafeAtPh74 => return,
            ComplexPhWindowEvaluation::JointSafeWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
                min_abs_charge,
                crashed_ph74_chains,
                ..
            } => (
                format!(
                    "{}/{} complex subunit(s) fall inside the pH 7.4 isoelectric precipitation zone (|pH - pI| <= 0.5 or |Z| < 2.0); joint complex-safe co-lysis window identified at pH {ph_min:.1}..{ph_max:.1} (optimal pH {optimal_ph:.1}, min subunit |Z| = {min_abs_charge:.2}).",
                    crashed_ph74_chains.len(),
                    chains.len(),
                ),
                format!(
                    "Co-lyse and purify complex at pH {optimal_ph:.1} using {recommended_buffer} (safe window pH {ph_min:.1}..{ph_max:.1}) with >= 150-300 mM NaCl."
                ),
            ),
            ComplexPhWindowEvaluation::NoJointSafeWindow {
                best_compromise_ph,
                best_compromise_buffer,
                min_crashed_subunits,
                crashed_ph74_chains,
            } => (
                format!(
                    "No single buffer pH in 5.5..9.0 keeps all {} subunits outside their isoelectric precipitation zones ({}/{} subunit(s) crash at pH 7.4; min conflict count = {min_crashed_subunits} near pH {best_compromise_ph:.1}).",
                    chains.len(),
                    crashed_ph74_chains.len(),
                    chains.len(),
                ),
                format!(
                    "Use high ionic strength (300-500 mM NaCl + 5-10% glycerol + 0.01-0.05% non-ionic detergent) around pH {best_compromise_ph:.1} ({best_compromise_buffer}) or purify acidic/basic sub-complexes separately before reconstitution."
                ),
            ),
        };
        for d in diagnostics.iter_mut() {
            if matches!(
                d.code.as_str(),
                "ISOELECTRIC_CRASH_PH74" | "ISOELECTRIC_3D_SHIFT_CRASH"
            ) && d.severity == ConstructDiagnosticSeverity::Warning
            {
                d.severity = ConstructDiagnosticSeverity::Info;
                let prev = d.remediation.take().unwrap_or_default();
                d.remediation = Some(if prev.is_empty() {
                    "Superseded by complex co-lysis pH directive (see COMPLEX_BUFFER_PH_CONFLICT)."
                        .to_owned()
                } else {
                    format!(
                        "Superseded by complex co-lysis pH directive (see COMPLEX_BUFFER_PH_CONFLICT). Monomer note: {prev}"
                    )
                });
            }
        }
        diagnostics.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            chain_index: None,
            chain_header: None,
            span_1based: None,
            code: "COMPLEX_BUFFER_PH_CONFLICT".to_owned(),
            message,
            remediation: Some(remediation),
            action_kind: None,
            action_payload: None,
        });
    }

    pub(super) fn evaluate_stage5_pdb_novelty(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
    ) -> PdbNoveltyEvaluation {
        let num_chains = parsed_chains.len().max(per_chain_hits.len());
        if num_chains <= 1 {
            return Self::evaluate_monomer_pdb_novelty(
                per_chain_hits.first().map_or(&[], Vec::as_slice),
            );
        }
        let shared = collect_bipartite_shared_pdb_assemblies(parsed_chains, per_chain_hits);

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

#[inline]
pub(in crate::service::audit) fn is_o2_labile_fes_hint(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("radical sam")
        || lower.contains("4fe-4s")
        || lower.contains("3fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("rieske")
        || matches!(raw.trim(), "SF4" | "F4S" | "FES" | "F3S")
}

struct StemCandidateAccumulator {
    asm: SharedPdbAssemblyDto,
    chain_pdb_ids: BTreeMap<usize, BTreeSet<String>>,
}

fn collect_bipartite_shared_pdb_assemblies(
    parsed_chains: &[ParsedFastaChain],
    per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
) -> Vec<SharedPdbAssemblyDto> {
    let mut by_stem: BTreeMap<String, StemCandidateAccumulator> = BTreeMap::new();
    for (chain_idx, hits) in per_chain_hits.iter().enumerate() {
        for hit in hits {
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let acc = by_stem
                .entry(stem.to_ascii_uppercase())
                .or_insert_with_key(|pdb_id| StemCandidateAccumulator {
                    asm: SharedPdbAssemblyDto {
                        pdb_id: pdb_id.clone(),
                        matched_chains: Vec::new(),
                        template_accessions: Vec::new(),
                        max_pct_id_1d: 0,
                        max_cov_query: 0,
                        max_tm_score: 0.0,
                    },
                    chain_pdb_ids: BTreeMap::new(),
                });
            acc.chain_pdb_ids
                .entry(chain_idx)
                .or_default()
                .insert(pdb_chain);
            if !acc.asm.template_accessions.contains(&hit.accession) {
                acc.asm.template_accessions.push(hit.accession.clone());
            }
            acc.asm.max_pct_id_1d = acc.asm.max_pct_id_1d.max(hit.pct_id_1d);
            acc.asm.max_cov_query = acc.asm.max_cov_query.max(hit.cov_query);
            acc.asm.max_tm_score = acc.asm.max_tm_score.max(hit.tm_score);
        }
    }

    let mut shared = Vec::new();
    for mut acc in by_stem.into_values() {
        let matched = select_bipartite_matched_query_chains(parsed_chains, &acc.chain_pdb_ids);
        if matched.len() >= 2 {
            acc.asm.matched_chains = matched;
            shared.push(acc.asm);
        }
    }
    shared.sort_by(|a, b| {
        b.matched_chains
            .len()
            .cmp(&a.matched_chains.len())
            .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
            .then_with(|| b.max_cov_query.cmp(&a.max_cov_query))
            .then_with(|| b.max_tm_score.total_cmp(&a.max_tm_score))
    });
    shared.truncate(8);
    shared
}

fn select_bipartite_matched_query_chains(
    parsed_chains: &[ParsedFastaChain],
    chain_pdb_ids: &BTreeMap<usize, BTreeSet<String>>,
) -> Vec<usize> {
    if chain_pdb_ids.len() < 2 {
        return Vec::new();
    }
    let mut distinct_pdb_chains: Vec<&str> = Vec::new();
    for set in chain_pdb_ids.values() {
        for c in set {
            if !distinct_pdb_chains.contains(&c.as_str()) {
                distinct_pdb_chains.push(c.as_str());
            }
        }
    }
    if distinct_pdb_chains.len() < 2 {
        return Vec::new();
    }
    let query_indices: Vec<usize> = chain_pdb_ids.keys().copied().collect();
    let mut pdb_owner: Vec<Option<usize>> = vec![None; distinct_pdb_chains.len()];
    let mut matched_q = Vec::new();
    for (qi_pos, &q_idx) in query_indices.iter().enumerate() {
        let mut visited = vec![false; distinct_pdb_chains.len()];
        let can_share_homomer = parsed_chains.get(q_idx).is_some_and(|pc| {
            matched_q.iter().any(|&prev| {
                parsed_chains
                    .get(prev)
                    .is_some_and(|ppc: &ParsedFastaChain| ppc.residues == pc.residues)
            })
        });
        if try_augment_bipartite(
            qi_pos,
            &query_indices,
            chain_pdb_ids,
            &distinct_pdb_chains,
            &mut visited,
            &mut pdb_owner,
        ) || can_share_homomer
        {
            matched_q.push(q_idx);
        }
    }
    matched_q.sort_unstable();
    matched_q
}

fn try_augment_bipartite(
    qi_pos: usize,
    query_indices: &[usize],
    chain_pdb_ids: &BTreeMap<usize, BTreeSet<String>>,
    distinct_pdb_chains: &[&str],
    visited: &mut [bool],
    pdb_owner: &mut [Option<usize>],
) -> bool {
    let q_idx = query_indices[qi_pos];
    let Some(cands) = chain_pdb_ids.get(&q_idx) else {
        return false;
    };
    for (p_idx, &p_name) in distinct_pdb_chains.iter().enumerate() {
        if visited[p_idx] || !cands.contains(p_name) {
            continue;
        }
        visited[p_idx] = true;
        if pdb_owner[p_idx].is_none_or(|prev_qi| {
            try_augment_bipartite(
                prev_qi,
                query_indices,
                chain_pdb_ids,
                distinct_pdb_chains,
                visited,
                pdb_owner,
            )
        }) {
            pdb_owner[p_idx] = Some(qi_pos);
            return true;
        }
    }
    false
}
