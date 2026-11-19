//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, & Stage-5 PDB Novelty
//! (`pvault_query::service::audit::multimer_novelty`).

use super::dto::{
    ChainViabilityDto, ConstructDiagnosticItemDto, ConstructDiagnosticState,
    ConstructNoveltyStatus, PdbSubunitMappingDto, SharedPdbAssemblyDto,
};
use pvault_core::biophysics::{
    ComplexPhWindowEvaluation, ComplexSubunitTitrationInput, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, evaluate_complex_colysis_ph_window,
};
use pvault_core::types::{P3dChainId, Residue, SeqHash64, SeqId};
use pvault_query::colabfold::{MultimerPairingSummary, ParsedFastaChain, SynthesizedPairedMsa};
use pvault_query::service::colabfold::{
    hit_raw_accession_source, normalize_colabfold_template_id, split_colabfold_template_and_chain,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::collections::BTreeMap;

pub(super) struct PdbNoveltyEvaluation {
    pub(super) novelty_status: ConstructNoveltyStatus,
    pub(super) novelty_note: String,
    pub(super) shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub(super) paralog_competition_diagnostics: Vec<ConstructDiagnosticItemDto>,
}

pub(super) struct ComplexPairingEvaluation {
    pub(super) compartment_conflict: bool,
    pub(super) compartment_summary: String,
    pub(super) paired_species_count: usize,
    pub(super) operon_pair_count: usize,
}

#[derive(Copy, Clone)]
pub(super) struct MultimerPairingContext<'a> {
    pub(super) vault_name: Option<&'a str>,
    pub(super) is_uniref_vault: bool,
    pub(super) has_paralog_competition: bool,
}

fn emit_monomer_pairing_skipped(
    chains: &[ChainViabilityDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    if let Some(first) = chains.first() {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_chain(
                first,
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                None,
                "MULTIMER_PAIRING_SKIPPED",
                "Single-chain monomer construct; inter-chain taxonomic species pairing, operon proximity, and compartment co-localization checks skipped.".to_owned(),
            )
            .with_state(ConstructDiagnosticState::Both),
        );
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

fn format_zero_paired_species_prose(
    num_chains: usize,
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
) -> (String, String) {
    let vault_scope = ctx
        .vault_name
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map_or_else(
            || "taxonomic pairing index".to_owned(),
            |v| format!("taxonomic pairing index ({v})"),
        );
    let has_partial_subset = num_chains >= 3
        && summary.max_subset_chains_paired >= 2
        && usize::from(summary.max_subset_chains_paired) < num_chains;
    let message = if has_partial_subset {
        if ctx.is_uniref_vault {
            let reason = if ctx.has_paralog_competition {
                "competing paralogous subunits or lineage-restricted family members prevent full N-way co-occurrence"
            } else {
                "one or more lineage-restricted subunits lack simultaneous taxonomic co-occurrence"
            };
            format!(
                "0 shared species found across all {num_chains} chains in {vault_scope} (up to {}/{num_chains} chains share a common species); {reason}.",
                summary.max_subset_chains_paired
            )
        } else {
            format!(
                "0 shared species found across all {num_chains} chains in {vault_scope} (up to {}/{num_chains} chains share a common species); audit against a wider taxonomic vault (e.g., UniRef30) for full N-way pairing.",
                summary.max_subset_chains_paired
            )
        }
    } else if ctx.has_paralog_competition {
        format!(
            "0 shared species found across all submitted chains simultaneously in {vault_scope}; competing paralogous subunits may represent alternative isoforms."
        )
    } else {
        format!(
            "0 shared species found across chains in {vault_scope}; chains may not co-evolve in the same organism."
        )
    };

    let active_vault_clause = ctx
        .vault_name
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map_or_else(String::new, |v| format!(" in active vault '{v}'"));
    let remediation = match (ctx.is_uniref_vault, ctx.has_paralog_competition) {
        (true, true) => format!(
            "Partition competing paralogous isoforms{active_vault_clause} into separate stoichiometric sub-complexes, or verify lineage-restricted accessory subunit pairing."
        ),
        (true, false) => format!(
            "Verify that all chains co-assemble in a shared taxon{active_vault_clause} or audit core sub-complexes separately when lineage-specific accessory subunits are present."
        ),
        (false, true) => format!(
            "Partition competing paralogous isoforms{active_vault_clause} into separate stoichiometric sub-complexes, or audit against a wider taxonomic vault (e.g., UniRef30)."
        ),
        (false, false) => format!(
            "Verify that chains form a biological complex in a shared taxon{active_vault_clause} or audit against a wider taxonomic vault (e.g., UniRef30)."
        ),
    };
    (message, remediation)
}

fn emit_multimer_pairing_and_compartment_outcome(
    chains: &[ChainViabilityDto],
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if has_multimer_compartment_conflict(chains) {
        let msg = "Compartment mismatch across chains (intracellular cytoplasm/nucleus vs. secreted/extracellular); verify biological co-localization.".to_owned();
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                "MULTIMER_COMPARTMENT_CONFLICT",
                msg.clone(),
            )
            .with_remediation(
                "Verify that all chains co-localize in the same subcellular compartment or crop extracellular chains to interacting cytosolic domains.",
            ),
        );
        return ComplexPairingEvaluation {
            compartment_conflict: true,
            compartment_summary: msg,
            paired_species_count,
            operon_pair_count,
        };
    }
    if paired_species_count == 0 {
        let has_partial_subset = summary.max_subset_chains_paired >= 2;
        let (msg, remediation) = format_zero_paired_species_prose(chains.len(), summary, ctx);
        let severity = if has_partial_subset {
            ConstructDiagnosticSeverity::Info
        } else {
            ConstructDiagnosticSeverity::Warning
        };
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                severity,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                "MULTIMER_ZERO_PAIRED_SPECIES",
                msg.clone(),
            )
            .with_remediation(remediation),
        );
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
    diagnostics.push(ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Pass,
        ConstructDiagnosticCategory::MultimerCoEvolution,
        "MULTIMER_SPECIES_PAIRING",
        msg.clone(),
    ));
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

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(super) fn is_uniref_or_metagenomic_vault(self, query_vault_name: Option<&str>) -> bool {
        if let Some(v) = query_vault_name {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                let lower = trimmed.to_ascii_lowercase();
                return lower.contains("uniref")
                    || lower.contains("env")
                    || lower.contains("mgnify")
                    || lower.contains("bfd");
            }
        }
        let meta = self.reader().metadata();
        for raw_sid in 1..=8_u32 {
            if let Some(sid) = SeqId::new(raw_sid)
                && let Ok(acc) = meta.get_accession(sid)
                && acc.starts_with("UniRef")
            {
                return true;
            }
        }
        false
    }

    pub(super) fn evaluate_complex_pairing_and_compartments(
        self,
        chains: &[ChainViabilityDto],
        paired_msa: Option<&SynthesizedPairedMsa>,
        precomputed_paired_counts: Option<MultimerPairingSummary>,
        ctx: MultimerPairingContext<'_>,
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
        emit_multimer_pairing_and_compartment_outcome(chains, summary, ctx, diagnostics)
    }

    fn count_paired_and_operon_rows(
        self,
        paired_msa: Option<&SynthesizedPairedMsa>,
    ) -> (usize, usize) {
        let Some(p) = paired_msa else {
            return (0, 0);
        };
        let meta = self.reader().metadata();
        let operon_cnt = (0..p.slab.len())
            .filter(|&row_idx| {
                let ids = p.slab.row_member_seq_ids(row_idx);
                ids.len() >= 2
                    && ids.windows(2).all(|w| {
                        let acc_a = meta.get_accession(w[0]).ok();
                        let acc_b = meta.get_accession(w[1]).ok();
                        let ra = pvault_query::colabfold::resolve_operon_numeric_id(
                            meta.accession_rank(w[0]),
                            acc_a.as_deref().unwrap_or(""),
                        );
                        let rb = pvault_query::colabfold::resolve_operon_numeric_id(
                            meta.accession_rank(w[1]),
                            acc_b.as_deref().unwrap_or(""),
                        );
                        ra.zip(rb).is_some_and(|(a, b)| a.abs_diff(b) <= 10)
                    })
            })
            .count();
        (p.slab.len(), operon_cnt)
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
            diagnostics.push(ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::ChemicalLiability,
                "APO_NO_COFACTOR_PASS",
                "0 prosthetic metal or organic cofactor motifs detected across construct chain(s) (apo-compatible).".to_owned(),
            ));
            return all_cofactors;
        }
        if all_cofactors.iter().any(|cf| is_o2_labile_fes_hint(cf)) {
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    "FE_S_CLUSTER_O2_LABILE_WARN",
                    format!(
                        "O2-labile iron-sulfur / Radical SAM cofactor motif(s) detected: {}.",
                        all_cofactors.join(", ")
                    ),
                )
                .with_remediation(
                    "Supplement expression media with Fe2+/S2- (ferric ammonium citrate + L-cysteine), co-express isc/suf Fe-S assembly operons, and purify under reducing/anaerobic conditions (never use oxidizing SHuffle/Origami strains).",
                ),
            );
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
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::ChemicalLiability,
                "COFACTOR_SUPPLEMENTATION_HINT",
                message,
            )
            .with_remediation(
                "Supplement expression media and lysis/purification buffers with required metal ions or prosthetic cofactors (omit EDTA for metalloproteins).",
            ),
        );
        all_cofactors
    }

    fn build_complex_colysis_ph_diagnostic(
        chains_len: usize,
        subunits: &[ComplexSubunitTitrationInput],
    ) -> ConstructDiagnosticItemDto {
        let (message, remediation) = match evaluate_complex_colysis_ph_window(subunits) {
            ComplexPhWindowEvaluation::AllSafeAtPh74 => {
                return ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Pass,
                    ConstructDiagnosticCategory::BufferAndIsoelectric,
                    "COMPLEX_BUFFER_PH_PASS",
                    format!(
                        "All {chains_len} complex subunits remain outside the pH 7.40 isoelectric precipitation zone (|7.40 - pI| > 0.50 and |Z| >= 1.50; compatible with HEPES pH 7.4 co-lysis)."
                    ),
                );
            }
            ComplexPhWindowEvaluation::JointSafeWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
                min_margin_ph: _,
                min_abs_charge,
                crashed_ph74_chains,
            } => (
                format!(
                    "{}/{chains_len} complex subunit(s) fall inside the pH 7.40 isoelectric precipitation zone (|pH - pI| <= 0.50 or |Z| < 1.50); joint complex-safe co-lysis window identified at pH {ph_min:.2}..{ph_max:.2} (optimal pH {optimal_ph:.2}, {recommended_buffer}, min subunit |Z| = {min_abs_charge:.2}).",
                    crashed_ph74_chains.len(),
                ),
                format!(
                    "Co-lyse and purify complex at pH {optimal_ph:.2} using {recommended_buffer} (safe window pH {ph_min:.2}..{ph_max:.2}) with >= 150-300 mM NaCl."
                ),
            ),
            ComplexPhWindowEvaluation::NoJointSafeWindow {
                crashed_ph74_chains,
                min_crashed_subunits,
            } => (
                format!(
                    "No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50 keeps all {chains_len} subunits outside their isoelectric precipitation zones ({}/{chains_len} subunit(s) crash at pH 7.40; min simultaneous crashes = {min_crashed_subunits}).",
                    crashed_ph74_chains.len(),
                ),
                "Lyse and IMAC-purify acidic and basic sub-complexes separately in non-chelating Good's alkanesulfonate buffers (MES/MOPS vs. HEPES/EPPS), then reconstitute at high ionic strength (300-500 mM NaCl + 5-10% glycerol)."
                    .to_owned(),
            ),
        };
        ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            "COMPLEX_BUFFER_PH_CONFLICT",
            message,
        )
        .with_remediation(remediation)
    }

    pub(super) fn evaluate_complex_colysis_ph_diagnostics(
        parsed_chains: &[ParsedFastaChain],
        chains: &[ChainViabilityDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        let _ = parsed_chains;
        if chains.len() < 2 {
            return;
        }
        let raw_subunits: Vec<ComplexSubunitTitrationInput> = chains
            .iter()
            .map(|dto| {
                ComplexSubunitTitrationInput::from_buffer_audit(
                    usize::try_from(dto.chain_id).unwrap_or(0),
                    dto.buffer_audit,
                )
            })
            .collect();
        let raw_diag = Self::build_complex_colysis_ph_diagnostic(chains.len(), &raw_subunits);

        let any_cropped = chains.iter().any(|c| c.cropped_buffer_audit.is_some());
        if !any_cropped {
            diagnostics.push(raw_diag);
            return;
        }

        let cropped_subunits: Vec<ComplexSubunitTitrationInput> = chains
            .iter()
            .map(|dto| {
                ComplexSubunitTitrationInput::from_buffer_audit(
                    usize::try_from(dto.chain_id).unwrap_or(0),
                    dto.cropped_buffer_audit.unwrap_or(dto.buffer_audit),
                )
            })
            .collect();
        let cropped_diag =
            Self::build_complex_colysis_ph_diagnostic(chains.len(), &cropped_subunits);

        if raw_diag.code == cropped_diag.code
            && raw_diag.severity == cropped_diag.severity
            && raw_diag.message == cropped_diag.message
            && raw_diag.remediation == cropped_diag.remediation
        {
            diagnostics.push(raw_diag.with_state(ConstructDiagnosticState::Both));
        } else {
            diagnostics.push(raw_diag.with_state(ConstructDiagnosticState::RawOnly));
            diagnostics.push(cropped_diag.with_state(ConstructDiagnosticState::CroppedOnly));
        }
    }

    pub(super) fn evaluate_stage5_pdb_novelty(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> PdbNoveltyEvaluation {
        let num_chains = parsed_chains.len().max(per_chain_hits.num_chains());
        if num_chains <= 1 {
            return Self::evaluate_monomer_pdb_novelty(per_chain_hits.hits_for_chain(0));
        }
        let (shared, paralog_competition_diagnostics) =
            collect_bipartite_shared_pdb_assemblies(parsed_chains, per_chain_hits, p3d_opt);

        if let Some(top) = shared.first() {
            let min_pct_id_1d = top
                .subunit_mappings
                .iter()
                .map(|m| m.pct_id_1d)
                .min()
                .unwrap_or(0);
            let min_cov_query = top
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .min()
                .unwrap_or(0);
            if top.subunit_mappings.len() == num_chains
                && min_pct_id_1d >= 70
                && min_cov_query >= 80
            {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::AlreadySolved,
                    novelty_note: format!(
                        "Experimental PDB co-complex {} already spans all {} chains at >= {}% sequence identity (>= {}% query coverage).",
                        top.pdb_id, num_chains, min_pct_id_1d, min_cov_query
                    ),
                    shared_pdb_assemblies: shared,
                    paralog_competition_diagnostics,
                }
            } else {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
                    novelty_note: format!(
                        "{} homologous multi-chain PDB complex(es) found (top: {} spanning {}/{} chains at {}% max identity, {}% query coverage).",
                        shared.len(),
                        top.pdb_id,
                        top.subunit_mappings.len(),
                        num_chains,
                        top.max_pct_id_1d,
                        top.max_cov_query
                    ),
                    shared_pdb_assemblies: shared,
                    paralog_competition_diagnostics,
                }
            }
        } else {
            PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelComplex,
                novelty_note:
                    "No shared experimental PDB assembly spans multiple query chains (novel quaternary interface candidate)."
                        .to_owned(),
                shared_pdb_assemblies: shared,
                paralog_competition_diagnostics,
            }
        }
    }

    fn evaluate_monomer_pdb_novelty(hits: &[P3dStructuralSearchHitDto]) -> PdbNoveltyEvaluation {
        let mut assemblies = Vec::new();
        for hit in hits {
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            let norm_stem =
                normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
            if norm_stem.len() != 4 || stem.len() != 4 {
                continue;
            }
            let pdb_id = norm_stem.to_ascii_uppercase();
            if assemblies
                .iter()
                .any(|a: &SharedPdbAssemblyDto| a.pdb_id == pdb_id)
            {
                continue;
            }
            assemblies.push(SharedPdbAssemblyDto {
                pdb_id,
                subunit_mappings: vec![PdbSubunitMappingDto {
                    query_chain_id: 1,
                    pdb_chain,
                    template_accession: hit.accession.clone(),
                    pct_id_1d: hit.pct_id_1d,
                    cov_query: hit.cov_query,
                    tm_score: hit.tm_score,
                }],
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
                    paralog_competition_diagnostics: Vec::new(),
                }
            } else if top.max_pct_id_1d >= 85 {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
                    novelty_note: format!(
                        "Experimental PDB template {} covers partial domain ({}% query coverage at {}% sequence identity; unmodeled domains/regions remain novel).",
                        top.pdb_id, top.max_cov_query, top.max_pct_id_1d
                    ),
                    shared_pdb_assemblies: assemblies,
                    paralog_competition_diagnostics: Vec::new(),
                }
            } else {
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
                    novelty_note: format!(
                        "Homologous experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                        top.pdb_id, top.max_pct_id_1d, top.max_cov_query
                    ),
                    shared_pdb_assemblies: assemblies,
                    paralog_competition_diagnostics: Vec::new(),
                }
            }
        } else {
            PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelMonomer,
                novelty_note: "No close experimental PDB template found in .p3d structure vault."
                    .to_owned(),
                shared_pdb_assemblies: assemblies,
                paralog_competition_diagnostics: Vec::new(),
            }
        }
    }
}

#[inline]
pub(crate) fn is_o2_labile_fes_hint(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("radical sam")
        || lower.contains("4fe-4s")
        || lower.contains("3fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("rieske")
        || matches!(raw.trim(), "SF4" | "F4S" | "FES" | "F3S")
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PolymerEntityKey {
    SeqHash { seq_hash64: u64, span_len: u16 },
    PdbChain(String),
}

struct QueryEquivalenceClass {
    canonical_key: (u64, Vec<Residue>),
    chain_indices: Vec<usize>,
}

#[derive(Clone)]
struct HitAlignmentSummary {
    pdb_chain: String,
    pct_id_1d: u8,
    cov_query: u8,
    tm_score: f32,
}

impl HitAlignmentSummary {
    fn rank_key(&self) -> (u8, u8, i32) {
        (self.pct_id_1d, self.cov_query, tm_milli_i32(self.tm_score))
    }

    fn is_strong_paralog_match(&self) -> bool {
        self.tm_score >= 0.60 || (self.pct_id_1d >= 35 && self.cov_query >= 50)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped tm_score in 0.0..=1.0 scaled by 1000.0 fits in 0..=1000 (i32)"
)]
#[inline]
fn tm_milli_i32(tm_score: f32) -> i32 {
    (tm_score.clamp(0.0, 1.0) * 1000.0).round() as i32
}

struct StemPolymerEntity {
    pdb_chains: BTreeMap<String, String>,
    siblings_expanded: bool,
    class_best: BTreeMap<usize, HitAlignmentSummary>,
    chain_best: BTreeMap<usize, HitAlignmentSummary>,
}

impl StemPolymerEntity {
    fn new() -> Self {
        Self {
            pdb_chains: BTreeMap::new(),
            siblings_expanded: false,
            class_best: BTreeMap::new(),
            chain_best: BTreeMap::new(),
        }
    }
}

struct ParalogWitness {
    is_multichain_assembly: bool,
    min_pct_id: u8,
    min_cov: u8,
    min_tm_milli: i32,
    pdb_id: String,
    pdb_chain: String,
    copy_count: usize,
}

impl ParalogWitness {
    fn is_better_than(&self, other: &Self) -> bool {
        let lhs = (
            self.is_multichain_assembly,
            self.min_pct_id,
            self.min_cov,
            self.min_tm_milli,
        );
        let rhs = (
            other.is_multichain_assembly,
            other.min_pct_id,
            other.min_cov,
            other.min_tm_milli,
        );
        lhs > rhs || (lhs == rhs && self.pdb_id < other.pdb_id)
    }
}

fn build_query_equivalence_classes(
    parsed_chains: &[ParsedFastaChain],
    num_chains: usize,
) -> (Vec<QueryEquivalenceClass>, Vec<usize>) {
    let mut classes: Vec<QueryEquivalenceClass> = Vec::new();
    for idx in 0..num_chains {
        if let Some(pc) = parsed_chains.get(idx) {
            if let Some(existing) = classes
                .iter_mut()
                .find(|c| c.canonical_key.1 == pc.residues)
            {
                existing.chain_indices.push(idx);
            } else {
                let hash = SeqHash64::compute(&pc.residues).get();
                classes.push(QueryEquivalenceClass {
                    canonical_key: (hash, pc.residues.clone()),
                    chain_indices: vec![idx],
                });
            }
        } else {
            let synthetic_key = u64::try_from(idx + 1).unwrap_or(1);
            classes.push(QueryEquivalenceClass {
                canonical_key: (synthetic_key, Vec::new()),
                chain_indices: vec![idx],
            });
        }
    }
    classes.sort_by(|a, b| a.canonical_key.cmp(&b.canonical_key));
    let mut chain_to_class = vec![0usize; num_chains];
    for (u, cls) in classes.iter().enumerate() {
        for &c_idx in &cls.chain_indices {
            if let Some(slot) = chain_to_class.get_mut(c_idx) {
                *slot = u;
            }
        }
    }
    (classes, chain_to_class)
}

fn resolve_hit_entity_and_expand_siblings(
    hit: &P3dStructuralSearchHitDto,
    pdb_id: &str,
    pdb_chain: &str,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    stem_entities: &mut BTreeMap<PolymerEntityKey, StemPolymerEntity>,
) -> PolymerEntityKey {
    if let Some(p3d) = p3d_opt
        && let Some(cid) = P3dChainId::new(hit.chain_id)
        && let Some(entry) = p3d.index_view().chain_entry(cid)
        && entry.span_len > 0
        && let Some(seq_hash) = SeqHash64::from_raw(entry.seq_hash64)
    {
        let key = PolymerEntityKey::SeqHash {
            seq_hash64: entry.seq_hash64,
            span_len: entry.span_len,
        };
        let ent = stem_entities
            .entry(key.clone())
            .or_insert_with(StemPolymerEntity::new);
        ent.pdb_chains
            .entry(pdb_chain.to_owned())
            .or_insert_with(|| hit.accession.clone());
        if !ent.siblings_expanded {
            ent.siblings_expanded = true;
            expand_p3d_stem_siblings(p3d, seq_hash, entry.span_len, pdb_id, &mut ent.pdb_chains);
        }
        return key;
    }
    let key = PolymerEntityKey::PdbChain(pdb_chain.to_owned());
    let ent = stem_entities
        .entry(key.clone())
        .or_insert_with(StemPolymerEntity::new);
    ent.pdb_chains
        .entry(pdb_chain.to_owned())
        .or_insert_with(|| hit.accession.clone());
    key
}

fn expand_p3d_stem_siblings(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    seq_hash: SeqHash64,
    expected_span_len: u16,
    pdb_id: &str,
    pdb_chains: &mut BTreeMap<String, String>,
) {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let src_filter = p3d.default_template_source_filter();
    for sib_cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
        let sib_idx = sib_cid.get() as usize;
        if !src_filter.accepts(soa.source(sib_idx)) {
            continue;
        }
        if view
            .chain_entry(sib_cid)
            .is_none_or(|se| se.span_len != expected_span_len)
        {
            continue;
        }
        let primary_acc = SeqId::new(sib_cid.get())
            .and_then(|sid| p3d.metadata().get_accession(sid).ok())
            .filter(|a| !a.is_empty());
        let Some(sib_acc) =
            primary_acc.or_else(|| p3d.secondary_accession(sib_cid).map(str::to_owned))
        else {
            continue;
        };
        let (sib_stem, sib_chain) = split_colabfold_template_and_chain(&sib_acc, sib_cid.get());
        if sib_stem.len() == 4 && sib_stem.eq_ignore_ascii_case(pdb_id) {
            pdb_chains.entry(sib_chain).or_insert(sib_acc);
        }
    }
}

fn upsert_best_hit(slot: &mut Option<HitAlignmentSummary>, cand: HitAlignmentSummary) {
    if slot
        .as_ref()
        .is_none_or(|prev| cand.rank_key() > prev.rank_key())
    {
        *slot = Some(cand);
    }
}

fn collect_bipartite_shared_pdb_assemblies(
    parsed_chains: &[ParsedFastaChain],
    per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) -> (Vec<SharedPdbAssemblyDto>, Vec<ConstructDiagnosticItemDto>) {
    let num_chains = parsed_chains.len().max(per_chain_hits.num_chains());
    let (classes, chain_to_class) = build_query_equivalence_classes(parsed_chains, num_chains);
    let mut by_stem: BTreeMap<String, BTreeMap<PolymerEntityKey, StemPolymerEntity>> =
        BTreeMap::new();

    for chain_idx in 0..per_chain_hits.num_chains() {
        let u = chain_to_class.get(chain_idx).copied().unwrap_or(0);
        for hit in per_chain_hits.hits_for_chain(chain_idx) {
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let pdb_id = stem.to_ascii_uppercase();
            let stem_entities = by_stem.entry(pdb_id.clone()).or_default();
            let key = resolve_hit_entity_and_expand_siblings(
                hit,
                &pdb_id,
                &pdb_chain,
                p3d_opt,
                stem_entities,
            );
            let Some(ent) = stem_entities.get_mut(&key) else {
                continue;
            };
            let summary = HitAlignmentSummary {
                pdb_chain,
                pct_id_1d: hit.pct_id_1d,
                cov_query: hit.cov_query,
                tm_score: hit.tm_score,
            };
            let mut cls_slot = ent.class_best.remove(&u);
            upsert_best_hit(&mut cls_slot, summary.clone());
            if let Some(best) = cls_slot {
                ent.class_best.insert(u, best);
            }
            let mut ch_slot = ent.chain_best.remove(&chain_idx);
            upsert_best_hit(&mut ch_slot, summary);
            if let Some(best) = ch_slot {
                ent.chain_best.insert(chain_idx, best);
            }
        }
    }

    let mut shared = Vec::new();
    let mut paralog_witnesses: BTreeMap<(usize, usize), ParalogWitness> = BTreeMap::new();
    for (pdb_id, stem_entities) in by_stem {
        let entities: Vec<StemPolymerEntity> = stem_entities.into_values().collect();
        let assignment = solve_entity_class_bipartite_matching(&classes, &entities);
        let mappings = materialize_stem_subunit_mappings(&classes, &entities, &assignment);
        let is_multichain = mappings.len() >= 2;
        record_paralog_competition_witnesses(
            &pdb_id,
            &entities,
            &assignment,
            is_multichain,
            &mut paralog_witnesses,
        );
        if is_multichain {
            let max_pct_id_1d = mappings.iter().map(|m| m.pct_id_1d).max().unwrap_or(0);
            let max_cov_query = mappings.iter().map(|m| m.cov_query).max().unwrap_or(0);
            let max_tm_score = mappings.iter().map(|m| m.tm_score).fold(0.0_f32, f32::max);
            shared.push(SharedPdbAssemblyDto {
                pdb_id,
                subunit_mappings: mappings,
                max_pct_id_1d,
                max_cov_query,
                max_tm_score,
            });
        }
    }

    let min_id = |asm: &SharedPdbAssemblyDto| {
        asm.subunit_mappings
            .iter()
            .map(|m| m.pct_id_1d)
            .min()
            .unwrap_or(0)
    };
    let min_cov = |asm: &SharedPdbAssemblyDto| {
        asm.subunit_mappings
            .iter()
            .map(|m| m.cov_query)
            .min()
            .unwrap_or(0)
    };
    shared.sort_by(|a, b| {
        b.subunit_mappings
            .len()
            .cmp(&a.subunit_mappings.len())
            .then_with(|| min_id(b).cmp(&min_id(a)))
            .then_with(|| min_cov(b).cmp(&min_cov(a)))
            .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
            .then_with(|| b.max_cov_query.cmp(&a.max_cov_query))
            .then_with(|| b.max_tm_score.total_cmp(&a.max_tm_score))
            .then_with(|| a.pdb_id.cmp(&b.pdb_id))
    });
    shared.truncate(8);

    let diags = build_paralog_competition_diagnostics(parsed_chains, &classes, paralog_witnesses);
    (shared, diags)
}

fn compute_class_entity_weight(
    cls: &QueryEquivalenceClass,
    ent: &StemPolymerEntity,
    u: usize,
) -> i64 {
    let Some(edge) = ent.class_best.get(&u) else {
        return 0;
    };
    let copies = cls.chain_indices.len().min(ent.pdb_chains.len());
    if copies == 0 {
        return 0;
    }
    let copies_i64 = i64::try_from(copies).unwrap_or(16);
    copies_i64 * 1_000_000_000
        + i64::from(edge.pct_id_1d) * 100_000
        + i64::from(edge.cov_query) * 1_000
        + i64::from(tm_milli_i32(edge.tm_score))
}

/// Exact integer Kuhn-Munkres (`Hungarian`) maximum-weight bipartite matching over
/// `M` canonical query equivalence classes (`M <= 16`) and `K` PDB polymer entities.
fn solve_entity_class_bipartite_matching(
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
) -> Vec<(usize, usize)> {
    let num_classes = classes.len();
    let num_entities = entities.len();
    if num_classes == 0 || num_entities == 0 {
        return Vec::new();
    }
    let dim = num_classes.max(num_entities);
    let mut weights = vec![vec![0_i64; dim]; dim];
    for (cls_idx, cls) in classes.iter().enumerate() {
        for (ent_idx, ent) in entities.iter().enumerate() {
            weights[cls_idx][ent_idx] = compute_class_entity_weight(cls, ent, cls_idx);
        }
    }

    // Standard 1-indexed O(dim^3) Hungarian maximization converted to minimization via `-weight`.
    let mut u_pot = vec![0_i64; dim + 1];
    let mut v_pot = vec![0_i64; dim + 1];
    let mut p_col = vec![0_usize; dim + 1];
    let mut way = vec![0_usize; dim + 1];

    for row_idx in 1..=dim {
        p_col[0] = row_idx;
        let mut j0 = 0_usize;
        let mut min_v = vec![i64::MAX / 4; dim + 1];
        let mut used = vec![false; dim + 1];
        loop {
            used[j0] = true;
            let i0 = p_col[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0_usize;
            for col_idx in 1..=dim {
                if used[col_idx] {
                    continue;
                }
                let cost = -weights[i0 - 1][col_idx - 1];
                let cur = cost - u_pot[i0] - v_pot[col_idx];
                if cur < min_v[col_idx] {
                    min_v[col_idx] = cur;
                    way[col_idx] = j0;
                }
                if min_v[col_idx] < delta {
                    delta = min_v[col_idx];
                    j1 = col_idx;
                }
            }
            for col_idx in 0..=dim {
                if used[col_idx] {
                    u_pot[p_col[col_idx]] += delta;
                    v_pot[col_idx] -= delta;
                } else {
                    min_v[col_idx] -= delta;
                }
            }
            j0 = j1;
            if p_col[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p_col[j0] = p_col[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs = Vec::new();
    for (col_idx, &row) in p_col.iter().enumerate().take(num_entities + 1).skip(1) {
        if row >= 1 && row <= num_classes {
            let cls_idx = row - 1;
            let ent_idx = col_idx - 1;
            if weights[cls_idx][ent_idx] > 0 {
                pairs.push((cls_idx, ent_idx));
            }
        }
    }
    pairs.sort_unstable_by_key(|&(cls_idx, ent_idx)| (cls_idx, ent_idx));
    pairs
}

fn materialize_stem_subunit_mappings(
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
) -> Vec<PdbSubunitMappingDto> {
    let mut mappings = Vec::new();
    for &(u, e) in assignment {
        let Some(cls) = classes.get(u) else {
            continue;
        };
        let Some(ent) = entities.get(e) else {
            continue;
        };
        let Some(class_edge) = ent.class_best.get(&u) else {
            continue;
        };
        let copies = cls.chain_indices.len().min(ent.pdb_chains.len());
        if copies == 1
            && let Some(acc) = ent.pdb_chains.get(&class_edge.pdb_chain)
        {
            let q_idx = cls.chain_indices[0];
            let hit = ent.chain_best.get(&q_idx).unwrap_or(class_edge);
            mappings.push(PdbSubunitMappingDto {
                query_chain_id: u32::try_from(q_idx + 1).unwrap_or(1),
                pdb_chain: class_edge.pdb_chain.clone(),
                template_accession: acc.clone(),
                pct_id_1d: hit.pct_id_1d,
                cov_query: hit.cov_query,
                tm_score: hit.tm_score,
            });
            continue;
        }
        for (&q_idx, (pdb_chain, acc)) in cls
            .chain_indices
            .iter()
            .zip(ent.pdb_chains.iter())
            .take(copies)
        {
            let hit = ent.chain_best.get(&q_idx).unwrap_or(class_edge);
            mappings.push(PdbSubunitMappingDto {
                query_chain_id: u32::try_from(q_idx + 1).unwrap_or(1),
                pdb_chain: pdb_chain.clone(),
                template_accession: acc.clone(),
                pct_id_1d: hit.pct_id_1d,
                cov_query: hit.cov_query,
                tm_score: hit.tm_score,
            });
        }
    }
    mappings.sort_by_key(|m| m.query_chain_id);
    mappings
}

fn record_paralog_competition_witnesses(
    pdb_id: &str,
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
    is_multichain_assembly: bool,
    witnesses: &mut BTreeMap<(usize, usize), ParalogWitness>,
) {
    for &(u, e) in assignment {
        let Some(ent) = entities.get(e) else {
            continue;
        };
        let Some(edge_u) = ent.class_best.get(&u) else {
            continue;
        };
        if !edge_u.is_strong_paralog_match() {
            continue;
        }
        for (&v, edge_v) in &ent.class_best {
            if v == u || !edge_v.is_strong_paralog_match() {
                continue;
            }
            let pair = if u < v { (u, v) } else { (v, u) };
            let cand = ParalogWitness {
                is_multichain_assembly,
                min_pct_id: edge_u.pct_id_1d.min(edge_v.pct_id_1d),
                min_cov: edge_u.cov_query.min(edge_v.cov_query),
                min_tm_milli: tm_milli_i32(edge_u.tm_score).min(tm_milli_i32(edge_v.tm_score)),
                pdb_id: pdb_id.to_owned(),
                pdb_chain: edge_u.pdb_chain.clone(),
                copy_count: ent.pdb_chains.len().max(1),
            };
            match witnesses.get(&pair) {
                Some(prev) if !cand.is_better_than(prev) => {}
                _ => {
                    witnesses.insert(pair, cand);
                }
            }
        }
    }
}

fn build_paralog_competition_diagnostics(
    parsed_chains: &[ParsedFastaChain],
    classes: &[QueryEquivalenceClass],
    witnesses: BTreeMap<(usize, usize), ParalogWitness>,
) -> Vec<ConstructDiagnosticItemDto> {
    let mut rows: Vec<((u32, u32), ConstructDiagnosticItemDto)> = Vec::new();
    for ((u_a, u_b), wit) in witnesses {
        let Some(idx_a) = classes
            .get(u_a)
            .and_then(|c| c.chain_indices.first().copied())
        else {
            continue;
        };
        let Some(idx_b) = classes
            .get(u_b)
            .and_then(|c| c.chain_indices.first().copied())
        else {
            continue;
        };
        let (lo_idx, hi_idx) = if idx_a < idx_b {
            (idx_a, idx_b)
        } else {
            (idx_b, idx_a)
        };
        let id_lo = u32::try_from(lo_idx + 1).unwrap_or(1);
        let id_hi = u32::try_from(hi_idx + 1).unwrap_or(2);
        let hdr_lo = parsed_chains
            .get(lo_idx)
            .map_or("chain", |c| c.header.as_str());
        let hdr_hi = parsed_chains
            .get(hi_idx)
            .map_or("chain", |c| c.header.as_str());
        let copy_noun = if wit.copy_count == 1 {
            "1 template copy"
        } else {
            "shared polymer entity"
        };
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::StructuralNovelty,
            "PARALOGOUS_SUBUNIT_COMPETITION",
            format!(
                "Non-identical paralogous subunits Chain #{id_lo} ('{hdr_lo}') and Chain #{id_hi} ('{hdr_hi}') compete for the same PDB polymer entity {}_{} ({copy_noun}); subunits may represent mutually exclusive alternative isoforms rather than a simultaneous stoichiometric assembly.",
                wit.pdb_id, wit.pdb_chain
            ),
        )
        .with_remediation(
            "Verify whether competing paralogs co-assemble simultaneously or partition them into separate isoform-specific sub-complex audits.",
        );
        rows.push(((id_lo, id_hi), diag));
    }
    rows.sort_by_key(|&(pair_ids, _)| pair_ids);
    rows.into_iter().map(|(_, d)| d).collect()
}
