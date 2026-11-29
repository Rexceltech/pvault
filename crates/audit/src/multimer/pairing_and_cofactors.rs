//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, & Complex Cofactor Aggregation.

use super::{ComplexPairingEvaluation, MultimerPairingContext};
use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{
    ChainViabilityDto, CofactorAnnotationDto, ConstructDiagnosticItemDto, SharedPdbAssemblyDto,
};
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};
use pvault_core::types::{ClusterId, SeqId, TaxId};
use pvault_query::colabfold::{
    CladeProjectionCache, DEFAULT_MAX_CLUSTERS, MAX_DISCORDANT_OUTLIER_CLADE_SPECIES,
    MajorCladeAnchor, MultimerPairingSummary, MultimerPairingWithTaxa, SynthesizedPairedMsa,
    is_synthetic_or_vector_tax_id,
};
use pvault_storage::backend::VaultStorage;

/// Minimum per-subunit 1D sequence identity (`>= 80%`) required for an experimental PDB
/// co-complex assembly to bridge conflicting macro-compartments (aligned bit-for-bit with
/// `coherence.rs` Rule 2).
const VERIFIED_COCOMPLEX_MIN_PCT_ID: u8 = 80;

/// Minimum per-subunit 1D sequence identity (`>= 50%`) required for an experimental PDB
/// co-complex assembly covering ALL unique valid subunits to bypass the `P1-9` deep-family
/// clade-breadth pairing guard (`INV-P1-9-CLADE-BREADTH-1`).
const P1_9_PDB_COCOMPLEX_MIN_PCT_ID: u8 = 50;

/// Minimum distinct admitted non-synthetic taxon count (`N_c >= 20`) required across every unique
/// valid subunit before the `P1-9` deep-family clade-breadth pairing guard activates, preserving
/// small synthetic unit-test vaults and lineage-restricted clusters (`INV-P1-9-CLADE-BREADTH-1`).
const P1_9_MIN_DEEP_CHAIN_TAXA: usize = 20;

/// Minimum surviving species-paired rows (`>= 5`) required on deep, zero-operon, non-PDB-solved
/// heteromer assemblies to claim biological co-evolution (`INV-P1-9-CLADE-BREADTH-1`).
const P1_9_MIN_DEEP_PAIRED_SPECIES_BREADTH: usize = 5;

/// Exact integer ratio (`3/5 = 60%`) for member-weighted major-clade dominance in Stage A.
const P1_9_DOMINANT_MEMBER_NUM: u64 = 3;
const P1_9_DOMINANT_MEMBER_DEN: u64 = 5;

/// Exact integer denominator (`10` => `< 10%`) for minority transgenic member-mass tail rejection
/// on discordant chains in Stage A.
const P1_9_MINORITY_MEMBER_FRACTION_INV: u64 = 10;

fn emit_homomer_coevolution_skipped(
    chains: &[ChainViabilityDto],
    total_chain_count: usize,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let hints = chains
        .first()
        .map_or(&[][..], |c| c.compartment_hints.as_slice());
    let compartment_summary = if hints.is_empty() {
        format!(
            "Homo-oligomer ({total_chain_count} identical copies; cross-family taxonomic/operon co-evolution pairing not applicable)."
        )
    } else {
        format!(
            "Homo-oligomer ({total_chain_count} identical copies; single subunit localization: {}).",
            hints.join(", ")
        )
    };
    diagnostics.push(ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::MultimerCoEvolution,
        AuditDiagnosticCode::HomomerCoevolutionSkipped,
        format!(
            "All {total_chain_count} chains share an identical subunit sequence (homo-oligomer); cross-family taxonomic species pairing and operon co-evolution checks do not apply."
        ),
    ));
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary,
        paired_species_count: 0,
        operon_pair_count: 0,
    }
}

fn emit_monomer_pairing_skipped(
    chains: &[ChainViabilityDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    if let Some(first) = chains.first() {
        diagnostics.push(ConstructDiagnosticItemDto::for_chain(
            first,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::MultimerCoEvolution,
            None,
            AuditDiagnosticCode::MultimerPairingSkipped,
            "Single-chain monomer construct; inter-chain taxonomic species pairing, operon proximity, and compartment co-localization checks skipped.".to_owned(),
        ));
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
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
) -> (String, String) {
    let unique_count = ctx.unique_subunit_count.max(1);
    let total_count = ctx.total_chain_count.max(unique_count);
    let scope_nouns = if unique_count < total_count {
        format!("{unique_count} unique subunit families ({total_count} total chains)")
    } else {
        format!("{unique_count} chains")
    };
    let sanitized_vault = ctx.vault_name.and_then(crate::dto::VaultLabel::sanitize);
    let vault_scope = sanitized_vault.as_deref().map_or_else(
        || "taxonomic pairing index".to_owned(),
        |v| format!("taxonomic pairing index ({v})"),
    );
    let has_partial_subset = unique_count >= 3
        && summary.max_subset_chains_paired >= 2
        && usize::from(summary.max_subset_chains_paired) < unique_count;
    let unit_noun = if unique_count < total_count {
        "unique subunits"
    } else {
        "chains"
    };
    let message = if has_partial_subset {
        if ctx.is_uniref_vault {
            let reason = if ctx.has_paralog_competition {
                "competing paralogous subunits or lineage-restricted family members prevent full N-way co-occurrence"
            } else {
                "one or more lineage-restricted subunits lack simultaneous taxonomic co-occurrence"
            };
            format!(
                "0 shared species found across all {scope_nouns} in {vault_scope} (up to {}/{unique_count} {unit_noun} share a common species); {reason}.",
                summary.max_subset_chains_paired
            )
        } else {
            format!(
                "0 shared species found across all {scope_nouns} in {vault_scope} (up to {}/{unique_count} {unit_noun} share a common species); audit against a wider taxonomic vault (e.g., UniRef30) for full N-way pairing.",
                summary.max_subset_chains_paired
            )
        }
    } else if ctx.has_paralog_competition {
        format!(
            "0 shared species found across all {scope_nouns} simultaneously in {vault_scope}; competing paralogous subunits may represent alternative isoforms."
        )
    } else {
        format!(
            "0 shared species found across {scope_nouns} in {vault_scope}; {unit_noun} may not co-evolve in the same organism."
        )
    };

    let active_vault_clause = sanitized_vault
        .as_deref()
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

struct CompartmentConflictSummary {
    intra_label: String,
    extra_label: String,
    chain_ids: Vec<u32>,
}

fn collect_compartment_conflict_summary(
    chains: &[ChainViabilityDto],
    chain_summaries: &[crate::ChainEvaluatedSummary],
) -> Option<CompartmentConflictSummary> {
    let mut intra_ids = Vec::new();
    let mut extra_ids = Vec::new();
    for chain in chains {
        let summary = chain_summaries
            .iter()
            .find(|s| s.chain_id == chain.chain_id);
        match classify_chain_conflict_compartment_with_summary(chain, summary) {
            ChainConflictCompartment::PureIntracellular => intra_ids.push(chain.chain_id),
            ChainConflictCompartment::PureExtracellular => extra_ids.push(chain.chain_id),
            ChainConflictCompartment::Abstain => {}
        }
    }
    if intra_ids.is_empty() || extra_ids.is_empty() {
        return None;
    }
    let intra_label = crate::diagnostics::complex_buffer::format_offending_chain_ids(&intra_ids);
    let extra_label = crate::diagnostics::complex_buffer::format_offending_chain_ids(&extra_ids);
    let mut chain_ids = intra_ids;
    chain_ids.extend(extra_ids);
    chain_ids.sort_unstable();
    chain_ids.dedup();
    Some(CompartmentConflictSummary {
        intra_label,
        extra_label,
        chain_ids,
    })
}

/// Closed mode selector for the shared experimental PDB co-complex verification predicate
/// (`INV-PR2-COCOMPLEX-SSOT-4`, `RW-9`).
#[derive(Copy, Clone)]
enum VerifiedCoComplexMode<'a> {
    /// Matches an assembly whose verified (`pct_id_1d >= 80`) subunit mappings bridge at least one
    /// `PureIntracellular` and at least one `PureExtracellular` conflicting chain (`coherence.rs` Rule 2).
    BridgingCompartmentConflict {
        conflict_chain_ids: &'a [u32],
        chain_summaries: &'a [crate::ChainEvaluatedSummary],
    },
    /// Matches an assembly whose verified (`pct_id_1d >= min_pct_id`) subunit mappings cover every
    /// distinct cargo-core unique valid subunit equivalence class (`>= 2` unique subunits,
    /// `INV-W2A-PARTITION-SEPARATION-4`).
    CoveringAllUniqueSubunits {
        valid_indices: &'a [usize],
        valid_partition: Option<&'a crate::sibling_assembly::SequenceEquivalencePartition>,
        min_pct_id: u8,
    },
}

fn find_bridging_compartment_conflict_pdb<'a>(
    chains: &[ChainViabilityDto],
    conflict_chain_ids: &[u32],
    chain_summaries: &[crate::ChainEvaluatedSummary],
    assemblies: &'a [SharedPdbAssemblyDto],
) -> Option<&'a str> {
    for asm in assemblies {
        let mut has_verified_intra = false;
        let mut has_verified_extra = false;
        for m in &asm.subunit_mappings {
            if m.pct_id_1d < VERIFIED_COCOMPLEX_MIN_PCT_ID
                || conflict_chain_ids.binary_search(&m.query_chain_id).is_err()
            {
                continue;
            }
            if let Some(chain) = chains.iter().find(|c| c.chain_id == m.query_chain_id) {
                let summary = chain_summaries
                    .iter()
                    .find(|s| s.chain_id == chain.chain_id);
                match classify_chain_conflict_compartment_with_summary(chain, summary) {
                    ChainConflictCompartment::PureIntracellular => has_verified_intra = true,
                    ChainConflictCompartment::PureExtracellular => has_verified_extra = true,
                    ChainConflictCompartment::Abstain => {}
                }
            }
            if has_verified_intra && has_verified_extra {
                return Some(asm.pdb_id.as_str());
            }
        }
    }
    None
}

fn find_covering_unique_subunits_pdb<'a>(
    chains: &[ChainViabilityDto],
    assemblies: &'a [SharedPdbAssemblyDto],
    valid_indices: &[usize],
    valid_partition: Option<&crate::sibling_assembly::SequenceEquivalencePartition>,
    min_pct_id: u8,
) -> Option<&'a str> {
    if let Some(part) = valid_partition {
        let unique_count = part.unique_count();
        if unique_count < 2 || assemblies.is_empty() {
            return None;
        }
        let mut covered_reps = Vec::with_capacity(unique_count);
        for asm in assemblies {
            covered_reps.clear();
            for mapping in &asm.subunit_mappings {
                if mapping.pct_id_1d < min_pct_id {
                    continue;
                }
                let Some(orig_idx) = mapping
                    .query_chain_id
                    .checked_sub(1)
                    .and_then(|v| usize::try_from(v).ok())
                else {
                    continue;
                };
                let Ok(sub_idx) = valid_indices.binary_search(&orig_idx) else {
                    continue;
                };
                let Some(&rep_idx) = part.chain_to_rep_idx.get(sub_idx) else {
                    continue;
                };
                if !covered_reps.contains(&rep_idx) {
                    covered_reps.push(rep_idx);
                    if covered_reps.len() == unique_count {
                        return Some(asm.pdb_id.as_str());
                    }
                }
            }
        }
        return None;
    }
    let unique_rep_ids: Vec<u32> = chains
        .iter()
        .filter(|c| c.identical_to_chain_id.is_none())
        .map(|c| c.chain_id)
        .collect();
    if unique_rep_ids.len() < 2 || assemblies.is_empty() {
        return None;
    }
    let mut covered_reps = Vec::with_capacity(unique_rep_ids.len());
    for asm in assemblies {
        covered_reps.clear();
        for mapping in &asm.subunit_mappings {
            if mapping.pct_id_1d < min_pct_id {
                continue;
            }
            let Some(chain) = chains.iter().find(|c| c.chain_id == mapping.query_chain_id) else {
                continue;
            };
            let rep_id = chain.identical_to_chain_id.unwrap_or(chain.chain_id);
            if unique_rep_ids.contains(&rep_id) && !covered_reps.contains(&rep_id) {
                covered_reps.push(rep_id);
                if covered_reps.len() == unique_rep_ids.len() {
                    return Some(asm.pdb_id.as_str());
                }
            }
        }
    }
    None
}

/// Shared experimental PDB co-complex verification predicate consumed by `MULTIMER_COMPARTMENT_CONFLICT`,
/// `MULTIMER_ZERO_PAIRED_SPECIES`, and `P1-9` clade-breadth pairing bypass (`INV-PR2-COCOMPLEX-SSOT-4`).
fn verified_co_complex_pdb<'a>(
    chains: &[ChainViabilityDto],
    assemblies: &'a [SharedPdbAssemblyDto],
    mode: VerifiedCoComplexMode<'_>,
) -> Option<&'a str> {
    match mode {
        VerifiedCoComplexMode::BridgingCompartmentConflict {
            conflict_chain_ids,
            chain_summaries,
        } => find_bridging_compartment_conflict_pdb(
            chains,
            conflict_chain_ids,
            chain_summaries,
            assemblies,
        ),
        VerifiedCoComplexMode::CoveringAllUniqueSubunits {
            valid_indices,
            valid_partition,
            min_pct_id,
        } => find_covering_unique_subunits_pdb(
            chains,
            assemblies,
            valid_indices,
            valid_partition,
            min_pct_id,
        ),
    }
}

fn emit_compartment_conflict_outcome(
    conflict: CompartmentConflictSummary,
    verified_pdb: Option<&str>,
    summary: MultimerPairingSummary,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if let Some(pdb_id) = verified_pdb {
        let msg = format!(
            "Compartment mismatch across chains (intracellular: {} vs. secreted/extracellular: {}), but experimental PDB co-complex '{}' (>= {VERIFIED_COCOMPLEX_MIN_PCT_ID}% subunit identity) proves physical complex formation.",
            conflict.intra_label, conflict.extra_label, pdb_id
        );
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                msg.clone(),
            )
            .with_chain_ids(conflict.chain_ids)
            .with_remediation(
                "Experimental PDB co-complex confirms physical binding; strip the secretory signal peptide/leader from the extracellular subunit if co-expressing both chains in a single cytosolic compartment (or purify separately and reconstitute in vitro).",
            ),
        );
        ComplexPairingEvaluation {
            compartment_conflict: false,
            compartment_summary: msg,
            paired_species_count,
            operon_pair_count,
        }
    } else {
        let msg = format!(
            "Compartment mismatch across chains (intracellular: {} vs. secreted/extracellular: {}); verify biological co-localization.",
            conflict.intra_label, conflict.extra_label
        );
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                msg.clone(),
            )
            .with_chain_ids(conflict.chain_ids)
            .with_remediation(
                "Verify that all chains co-localize in the same subcellular compartment or crop extracellular chains to interacting cytosolic domains.",
            ),
        );
        ComplexPairingEvaluation {
            compartment_conflict: true,
            compartment_summary: msg,
            paired_species_count,
            operon_pair_count,
        }
    }
}

fn emit_multimer_pairing_and_compartment_outcome(
    chains: &[ChainViabilityDto],
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if let Some(conflict) = collect_compartment_conflict_summary(chains, ctx.chain_summaries) {
        let verified_pdb = verified_co_complex_pdb(
            chains,
            ctx.shared_pdb_assemblies,
            VerifiedCoComplexMode::BridgingCompartmentConflict {
                conflict_chain_ids: &conflict.chain_ids,
                chain_summaries: ctx.chain_summaries,
            },
        );
        return emit_compartment_conflict_outcome(conflict, verified_pdb, summary, diagnostics);
    }
    if paired_species_count == 0 {
        let verified_pdb = verified_co_complex_pdb(
            chains,
            ctx.shared_pdb_assemblies,
            VerifiedCoComplexMode::CoveringAllUniqueSubunits {
                valid_indices: ctx.valid_indices,
                valid_partition: ctx.valid_partition,
                min_pct_id: VERIFIED_COCOMPLEX_MIN_PCT_ID,
            },
        );
        let (severity, msg, remediation) = if let Some(pdb_id) = verified_pdb {
            let vault_scope = ctx
                .vault_name
                .and_then(crate::dto::VaultLabel::sanitize)
                .map_or_else(
                    || "taxonomic pairing index".to_owned(),
                    |v| format!("taxonomic pairing index ({v})"),
                );
            (
                ConstructDiagnosticSeverity::Info,
                format!(
                    "0 shared species found in {vault_scope}, but experimental PDB co-complex '{pdb_id}' (>= {VERIFIED_COCOMPLEX_MIN_PCT_ID}% subunit identity across all unique subunits) confirms physical complex formation (typical for host-pathogen interfaces, cleaved proprotein chains, or cross-species co-complexes)."
                ),
                format!(
                    "Experimental PDB co-complex {pdb_id} already verifies physical assembly; co-evolutionary species pairing is not required to validate this interface."
                ),
            )
        } else {
            let has_partial_subset = ctx.unique_subunit_count >= 3
                && summary.max_subset_chains_paired >= 2
                && usize::from(summary.max_subset_chains_paired) < ctx.unique_subunit_count;
            let (msg, remediation) = format_zero_paired_species_prose(summary, ctx);
            let severity = if has_partial_subset {
                ConstructDiagnosticSeverity::Info
            } else {
                ConstructDiagnosticSeverity::Warning
            };
            (severity, msg, remediation)
        };
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                severity,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerZeroPairedSpecies,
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
    let msg = if ctx.unique_subunit_count < ctx.total_chain_count {
        format!(
            "{paired_species_count} species-paired ortholog rows across {} unique subunit families ({} total chains; {operon_pair_count} operon-proximal pairs, rank delta <= 10).",
            ctx.unique_subunit_count, ctx.total_chain_count
        )
    } else {
        format!(
            "{paired_species_count} species-paired ortholog rows ({operon_pair_count} operon-proximal pairs, rank delta <= 10)."
        )
    };
    diagnostics.push(ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Pass,
        ConstructDiagnosticCategory::MultimerCoEvolution,
        AuditDiagnosticCode::MultimerSpeciesPairing,
        msg.clone(),
    ));
    ComplexPairingEvaluation {
        compartment_conflict: false,
        compartment_summary: msg,
        paired_species_count,
        operon_pair_count,
    }
}

/// Closed macro-compartment classification for multimer co-localization conflict detection
/// (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChainConflictCompartment {
    Abstain = 0,
    PureIntracellular = 1,
    PureExtracellular = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ChainConflictCompartment>>() == 1);

/// Returns `true` iff `hints` represent a peripheral inner-leaflet / prenylated cytosolic protein
/// (`cell_membrane` / `plasma_membrane` paired with an intracellular/cytoplasmic hint, zero
/// extracellular/secretory-organelle/outer-membrane hints) backed by 0 TM helices, 0 signal
/// peptide, and `< 2` oxidizing 3D disulfides (`INV-PR3-RW7-PERIPHERAL-MEMBRANE-5`).
fn is_peripheral_inner_leaflet_cytosolic(
    chain: &ChainViabilityDto,
    summary: Option<&crate::ChainEvaluatedSummary>,
) -> bool {
    let has_sp_or_mem_topology = summary.map_or_else(
        || {
            chain.tm_helices > 0
                || chain.has_signal_peptide
                || crate::chain_eval::ChainTopologyClass::has_outer_membrane_hint(
                    &chain.compartment_hints,
                )
        },
        |s| {
            s.biology.topology != crate::chain_eval::ChainTopologyClass::Globular
                || s.biology.signal_peptide.is_active()
                || matches!(
                    s.cleavage_mechanism,
                    pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase
                )
        },
    );
    if has_sp_or_mem_topology {
        return false;
    }
    let total_oxidizing_disulfides = chain.surface_audit.as_ref().map_or(0usize, |surf| {
        let non_cxxc = surf
            .disulfide_pairs
            .iter()
            .filter(|pair| pair.res_j_1based.get().abs_diff(pair.res_i_1based.get()) >= 4)
            .count();
        non_cxxc.saturating_add(usize::from(surf.interchain_disulfide_cysteines_count))
    });
    if total_oxidizing_disulfides >= 2 {
        return false;
    }
    let mut has_cell_membrane = false;
    let mut has_intracellular = false;
    for hint in &chain.compartment_hints {
        let lower = hint.to_ascii_lowercase();
        if lower.contains("secreted")
            || lower.contains("extracellular")
            || lower.contains("periplasm")
            || lower.contains("outer_membrane")
            || lower.contains("outer membrane")
            || lower.contains("endoplasmic")
            || lower.contains("golgi")
            || lower.contains("lysosome")
            || lower.contains("vacuole")
            || lower.contains("endosome")
            || lower.contains("exosome")
        {
            return false;
        }
        if lower.contains("cell_membrane")
            || lower.contains("cell membrane")
            || lower.contains("plasma_membrane")
            || lower.contains("plasma membrane")
        {
            has_cell_membrane = true;
        } else if lower.contains("membrane") {
            return false;
        }
        if lower.contains("cytoplasm")
            || lower.contains("cytosol")
            || lower.contains("intracellular")
            || lower.contains("nucleus")
            || lower.contains("mitochondri")
            || lower.contains("chloroplast")
            || lower.contains("peroxisome")
        {
            has_intracellular = true;
        }
    }
    has_cell_membrane && has_intracellular
}

/// Classifies a chain into a pure conflict macro-compartment using curated/consensus
/// `compartment_hints` first (with peripheral inner-leaflet cytosolic recognition for 0-TM/0-SP
/// `cell_membrane` + intracellular chains under `INV-PR3-RW7-PERIPHERAL-MEMBRANE-5`), falling back
/// to first-principles biophysical indicators (`SP || >= 2 non-CXXC 3D disulfides` vs.
/// `!SP && tm_helices == 0 && non_cxxc_disulfides == 0`) strictly when `compartment_hints` is empty
/// (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[must_use]
pub(crate) fn classify_chain_conflict_compartment(
    chain: &ChainViabilityDto,
) -> ChainConflictCompartment {
    classify_chain_conflict_compartment_with_summary(chain, None)
}

#[must_use]
fn classify_chain_conflict_compartment_with_summary(
    chain: &ChainViabilityDto,
    summary: Option<&crate::ChainEvaluatedSummary>,
) -> ChainConflictCompartment {
    if !chain.compartment_hints.is_empty() {
        return match crate::linkers_orthologs::CompartmentHintClass::classify(
            &chain.compartment_hints,
        ) {
            crate::linkers_orthologs::CompartmentHintClass::PureExtracellular => {
                ChainConflictCompartment::PureExtracellular
            }
            crate::linkers_orthologs::CompartmentHintClass::PureCytoplasmic
            | crate::linkers_orthologs::CompartmentHintClass::PureIntracellularOrganelle => {
                ChainConflictCompartment::PureIntracellular
            }
            crate::linkers_orthologs::CompartmentHintClass::MixedOrUnknown
                if is_peripheral_inner_leaflet_cytosolic(chain, summary) =>
            {
                ChainConflictCompartment::PureIntracellular
            }
            crate::linkers_orthologs::CompartmentHintClass::Empty
            | crate::linkers_orthologs::CompartmentHintClass::MembraneOrSecretoryOrganelle
            | crate::linkers_orthologs::CompartmentHintClass::MixedOrUnknown => {
                ChainConflictCompartment::Abstain
            }
        };
    }

    let has_tm = summary.map_or(chain.tm_helices > 0, |s| {
        s.biology.topology != crate::chain_eval::ChainTopologyClass::Globular
    });
    if has_tm {
        return ChainConflictCompartment::Abstain;
    }
    let has_sp = summary.map_or(chain.has_signal_peptide, |s| {
        s.biology.signal_peptide.is_active()
            || matches!(
                s.cleavage_mechanism,
                pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase
            )
    });
    let Some(surf) = chain.surface_audit.as_ref() else {
        // Without a 3D structure to verify disulfides, 0 observed 3D disulfides is missing data
        // rather than proof of an intracellular disulfide-free fold (`INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`).
        return if has_sp {
            ChainConflictCompartment::PureExtracellular
        } else {
            ChainConflictCompartment::Abstain
        };
    };
    let non_cxxc_disulfides = surf
        .disulfide_pairs
        .iter()
        .filter(|pair| pair.res_j_1based.get().abs_diff(pair.res_i_1based.get()) >= 4)
        .count();
    let interchain_disulfides = usize::from(surf.interchain_disulfide_cysteines_count);
    let total_oxidizing_disulfides = non_cxxc_disulfides.saturating_add(interchain_disulfides);
    if has_sp || total_oxidizing_disulfides >= 2 {
        ChainConflictCompartment::PureExtracellular
    } else if !has_sp && !has_tm && total_oxidizing_disulfides == 0 {
        ChainConflictCompartment::PureIntracellular
    } else {
        ChainConflictCompartment::Abstain
    }
}

#[cfg(test)]
pub(crate) fn has_multimer_compartment_conflict(chains: &[ChainViabilityDto]) -> bool {
    let mut has_intracellular = false;
    let mut has_extracellular = false;
    for chain in chains {
        match classify_chain_conflict_compartment(chain) {
            ChainConflictCompartment::PureIntracellular => has_intracellular = true,
            ChainConflictCompartment::PureExtracellular => has_extracellular = true,
            ChainConflictCompartment::Abstain => {}
        }
    }
    has_intracellular && has_extracellular
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn is_uniref_or_metagenomic_vault(self, query_vault_name: Option<&str>) -> bool {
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

    pub(crate) fn evaluate_complex_pairing_and_compartments(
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
        if ctx.unique_subunit_count == 1 && ctx.total_chain_count >= 2 {
            return emit_homomer_coevolution_skipped(chains, ctx.total_chain_count, diagnostics);
        }
        let summary = precomputed_paired_counts.unwrap_or_else(|| {
            let (paired_species_count, operon_pair_count) =
                self.count_paired_and_operon_rows(paired_msa);
            let total_chains = u8::try_from(ctx.unique_subunit_count.max(1)).unwrap_or(u8::MAX);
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

    pub(crate) fn count_paired_and_operon_rows(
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

    pub(crate) fn emit_classified_cofactor_diagnostics_with_host(
        all_annotations: &[CofactorAnnotationDto],
        effective_host: pvault_core::biophysics::EffectiveExpressionHost,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        let buckets = partition_cofactor_buckets(all_annotations);

        if !buckets.fes_labels.is_empty() {
            let fes_remediation = if effective_host.is_ecoli() {
                "Supplement expression media with Fe2+/S2- (ferric ammonium citrate + L-cysteine), co-express isc/suf Fe-S assembly operons, and purify under reducing/anaerobic conditions (never use oxidizing SHuffle/Origami strains)."
            } else {
                "Supplement expression media with bioavailable iron/cysteine, maintain reducing/anaerobic purification conditions (1-5 mM TCEP/DTT, degassed buffers), and avoid oxidizing secretory compartments to protect O2-labile Fe-S clusters."
            };
            let mut item = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::FeSClusterO2LabileWarn,
                format!(
                    "O2-labile iron-sulfur / Radical SAM prosthetic cofactor(s) detected: {}.",
                    buckets.fes_labels.join(", ")
                ),
            )
            .with_chain_ids(buckets.fes_chain_ids.clone())
            .with_remediation(fes_remediation);
            if let Some(post) = buckets.fes_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
                );
            }
            diagnostics.push(item);
        }
        if !buckets.prosthetic.is_empty() {
            let message = buckets.prosthetic.format_message(
                "Structurally coordinated prosthetic metal / redox cofactor(s) verified",
                "Prosthetic metal / redox cofactor candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            );
            let mut item = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::CofactorSupplementationHint,
                message,
            )
            .with_chain_ids(buckets.prosthetic.chain_ids.clone())
            .with_remediation(
                "Supplement expression media and lysis/purification buffers with the required prosthetic metal ions or tight redox cofactors (omit EDTA for metalloproteins).",
            );
            if let Some(post) = buckets.prosthetic.best_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
                );
            }
            diagnostics.push(item);
        }
        if !buckets.folding.is_empty() {
            let message = buckets.folding.format_message(
                "3D-verified folding-essential ligand(s) detected",
                "Folding-essential ligand candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            );
            let mut item = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::CofactorBufferStabilityHint,
                message,
            )
            .with_chain_ids(buckets.folding.chain_ids.clone())
            .with_remediation(
                "Include required fold-stabilizing divalent cations (e.g., 1-5 mM Mg2+/Mn2+/Ca2+, omitting EDTA) or tight nucleotide stabilizers (e.g., GDP/GTP) in lysis and purification buffers.",
            );
            if let Some(post) = buckets.folding.best_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
                );
            }
            diagnostics.push(item);
        }
        if !buckets.substrate.is_empty() {
            let message = buckets.substrate.format_message(
                "3D-observed reversible catalytic substrate / co-substrate(s)",
                "Reversible catalytic substrate / co-substrate motif(s) (unverified in 3D)",
            );
            let mut item = ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::CofactorSubstrateNote,
                message,
            )
            .with_chain_ids(buckets.substrate.chain_ids.clone())
            .with_remediation(
                "Assay and co-crystallization reference only; reversible catalytic substrates do NOT require expression-media supplementation.",
            );
            if let Some(post) = buckets.substrate.best_posterior {
                item = item.with_calibrated_evidence(
                    pvault_core::biophysics::project_cofactor_diagnostic_evidence(&post),
                );
            }
            diagnostics.push(item);
        }
        if buckets.has_only_small_molecule_ligands() {
            emit_small_molecule_ligand_diagnostic(&buckets.small_molecule, diagnostics);
        }
    }

    #[cfg(test)]
    pub(crate) fn emit_classified_cofactor_diagnostics(
        all_annotations: &[CofactorAnnotationDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        Self::emit_classified_cofactor_diagnostics_with_host(
            all_annotations,
            pvault_core::biophysics::EffectiveExpressionHost::EColi,
            diagnostics,
        );
    }

    pub(crate) fn collect_complex_cofactors_with_host(
        chains: &[ChainViabilityDto],
        effective_host: pvault_core::biophysics::EffectiveExpressionHost,
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> Vec<CofactorAnnotationDto> {
        let mut all_annotations: Vec<CofactorAnnotationDto> = Vec::new();
        for c in chains {
            for ann in &c.cofactors {
                let mut attributed = ann.clone();
                // P1-5: Clear chain-local `binding_span` strictly BEFORE canonical upsert so
                // complex-level `report.cofactors` never leaks cross-chain coordinates or emits
                // duplicate rows when two chains bind the same cofactor at disjoint spans.
                attributed.binding_span = None;
                attributed.chain_ids = vec![c.chain_id];
                crate::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical(
                    &mut all_annotations,
                    attributed,
                );
            }
        }
        if all_annotations.is_empty() {
            diagnostics.push(ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Skipped,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::CofactorCheckSkipped,
                "No BioLiP2-filtered 3D holo ligand or sequence/UniProt metal/cofactor motif detected; cofactor supplementation check skipped (apo-compatible unless an unmodeled ligand is required).".to_owned(),
            ));
            return all_annotations;
        }
        Self::emit_classified_cofactor_diagnostics_with_host(
            &all_annotations,
            effective_host,
            diagnostics,
        );
        all_annotations
    }

    #[cfg(test)]
    pub(crate) fn collect_complex_cofactors(
        chains: &[ChainViabilityDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> Vec<CofactorAnnotationDto> {
        Self::collect_complex_cofactors_with_host(
            chains,
            pvault_core::biophysics::EffectiveExpressionHost::EColi,
            diagnostics,
        )
    }
}

#[derive(Default)]
struct CofactorClassBucket<'a> {
    verified_labels: Vec<&'a str>,
    candidate_labels: Vec<&'a str>,
    chain_ids: Vec<u32>,
    best_posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    best_posterior_label: Option<&'a str>,
}

fn select_stronger_cofactor_posterior<'a>(
    cur_post: &mut Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    cur_label: &mut Option<&'a str>,
    cand_post: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    cand_label: &'a str,
) {
    let Some(pb) = cand_post else {
        return;
    };
    let replace = match (*cur_post, *cur_label) {
        (None, _) => true,
        (Some(pa), Some(la)) => {
            pb.p_cofactor.total_cmp(&pa.p_cofactor).is_gt()
                || (pb.p_cofactor.total_cmp(&pa.p_cofactor).is_eq()
                    && (pb.evidence_terms.len() > pa.evidence_terms.len()
                        || (pb.evidence_terms.len() == pa.evidence_terms.len() && cand_label < la)))
        }
        (Some(pa), None) => pb.p_cofactor.total_cmp(&pa.p_cofactor).is_ge(),
    };
    if replace {
        *cur_post = Some(pb);
        *cur_label = Some(cand_label);
    }
}

fn extend_unique_sorted_chain_ids(dst: &mut Vec<u32>, src: &[u32]) {
    if src.is_empty() {
        return;
    }
    dst.extend(src.iter().copied().filter(|&id| id > 0));
    dst.sort_unstable();
    dst.dedup();
}

impl<'a> CofactorClassBucket<'a> {
    #[inline]
    fn push(
        &mut self,
        label: &'a str,
        verified_3d: bool,
        chain_ids: &[u32],
        posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    ) {
        if verified_3d {
            self.verified_labels.push(label);
        } else {
            self.candidate_labels.push(label);
        }
        extend_unique_sorted_chain_ids(&mut self.chain_ids, chain_ids);
        select_stronger_cofactor_posterior(
            &mut self.best_posterior,
            &mut self.best_posterior_label,
            posterior,
            label,
        );
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.verified_labels.is_empty() && self.candidate_labels.is_empty()
    }

    fn format_message(&self, verified_prefix: &str, candidate_prefix: &str) -> String {
        match (
            self.verified_labels.is_empty(),
            self.candidate_labels.is_empty(),
        ) {
            (false, true) => format!("{verified_prefix}: {}.", self.verified_labels.join(", ")),
            (true, false) => format!("{candidate_prefix}: {}.", self.candidate_labels.join(", ")),
            (false, false) => format!(
                "{verified_prefix}: {}; additional unverified 1D candidate(s): {}.",
                self.verified_labels.join(", "),
                self.candidate_labels.join(", ")
            ),
            (true, true) => String::new(),
        }
    }
}

#[derive(Default)]
struct ClassifiedCofactorBuckets<'a> {
    fes_labels: Vec<&'a str>,
    fes_chain_ids: Vec<u32>,
    fes_posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
    fes_posterior_label: Option<&'a str>,
    prosthetic: CofactorClassBucket<'a>,
    folding: CofactorClassBucket<'a>,
    substrate: CofactorClassBucket<'a>,
    small_molecule: CofactorClassBucket<'a>,
}

impl ClassifiedCofactorBuckets<'_> {
    #[inline]
    fn has_only_small_molecule_ligands(&self) -> bool {
        self.fes_labels.is_empty()
            && self.prosthetic.is_empty()
            && self.folding.is_empty()
            && self.substrate.is_empty()
            && !self.small_molecule.is_empty()
    }
}

fn emit_small_molecule_ligand_diagnostic(
    small_molecule: &CofactorClassBucket<'_>,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let message = if !small_molecule.verified_labels.is_empty()
        && small_molecule.candidate_labels.is_empty()
    {
        format!(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket: {}. Pocket residues are protected from surface mutagenesis.",
            small_molecule.verified_labels.join(", ")
        )
    } else if small_molecule.verified_labels.is_empty() {
        format!(
            "Sequence/annotation small-molecule ligand or enzyme hint(s) without 3D holo verification: {}.",
            small_molecule.candidate_labels.join(", ")
        )
    } else {
        format!(
            "3D-observed non-cofactor small-molecule ligand / inhibitor(s) bound in template pocket: {} (pocket residues protected from surface mutagenesis); additional unverified 1D annotation hint(s): {}.",
            small_molecule.verified_labels.join(", "),
            small_molecule.candidate_labels.join(", ")
        )
    };
    diagnostics.push(
        ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            AuditDiagnosticCode::CofactorSmallMoleculeLigandNote,
            message,
        )
        .with_chain_ids(small_molecule.chain_ids.clone())
        .with_remediation(
            "Reference only; non-cofactor small-molecule ligands, synthetic inhibitors, or sequence enzyme annotations do NOT require expression-media supplementation.",
        ),
    );
}

fn partition_cofactor_buckets(
    all_annotations: &[CofactorAnnotationDto],
) -> ClassifiedCofactorBuckets<'_> {
    use pvault_core::types::CofactorClass;

    let mut b = ClassifiedCofactorBuckets::default();
    for ann in all_annotations {
        match ann.cofactor_class {
            CofactorClass::ProstheticMetalOrRedox => {
                if is_o2_labile_fes_hint(&ann.label) {
                    b.fes_labels.push(&ann.label);
                    extend_unique_sorted_chain_ids(&mut b.fes_chain_ids, &ann.chain_ids);
                    select_stronger_cofactor_posterior(
                        &mut b.fes_posterior,
                        &mut b.fes_posterior_label,
                        ann.bayesian_posterior,
                        &ann.label,
                    );
                } else {
                    b.prosthetic.push(
                        &ann.label,
                        ann.verified_3d,
                        &ann.chain_ids,
                        ann.bayesian_posterior,
                    );
                }
            }
            CofactorClass::FoldingEssentialLigand => {
                b.folding.push(
                    &ann.label,
                    ann.verified_3d,
                    &ann.chain_ids,
                    ann.bayesian_posterior,
                );
            }
            CofactorClass::ReversibleCatalyticSubstrate => {
                b.substrate.push(
                    &ann.label,
                    ann.verified_3d,
                    &ann.chain_ids,
                    ann.bayesian_posterior,
                );
            }
            CofactorClass::SmallMoleculeLigandOrInhibitor => {
                b.small_molecule
                    .push(&ann.label, ann.verified_3d, &ann.chain_ids, None);
            }
        }
    }
    b
}

/// Returns `true` iff a single experimental PDB assembly in `shared_pdb_assemblies` maps (at
/// `pct_id_1d >= 50`) ALL `valid_partition.unique_count()` distinct valid subunit equivalence
/// classes (`INV-P1-9-CLADE-BREADTH-1`). Homomer PDBs inside `A2B` assemblies and partial 2-chain
/// PDB sub-assemblies inside `ABC` assemblies return `false`.
fn has_full_unique_subunit_pdb_cocomplex(
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    valid_indices: &[usize],
    valid_partition: &crate::sibling_assembly::SequenceEquivalencePartition,
) -> bool {
    verified_co_complex_pdb(
        &[],
        shared_pdb_assemblies,
        VerifiedCoComplexMode::CoveringAllUniqueSubunits {
            valid_indices,
            valid_partition: Some(valid_partition),
            min_pct_id: P1_9_PDB_COCOMPLEX_MIN_PCT_ID,
        },
    )
    .is_some()
}

#[derive(Copy, Clone, Debug)]
struct MemberCladeCountEntry {
    anchor: MajorCladeAnchor,
    direct_member_count: u32,
    direct_species_count: u32,
}

#[derive(Default)]
struct ChainMemberCladeProfile {
    distinct_taxa_count: usize,
    total_admitted_members: u32,
    dominant_clade: Option<MajorCladeAnchor>,
    has_dominant_member_share: bool,
    entries: Vec<MemberCladeCountEntry>,
}

impl ChainMemberCladeProfile {
    #[inline]
    fn directional_member_count(&self, target: MajorCladeAnchor) -> u32 {
        let mut sum = 0u32;
        for entry in &self.entries {
            if target.contains_or_equals(entry.anchor) {
                sum = sum.saturating_add(entry.direct_member_count);
            }
        }
        sum
    }

    #[inline]
    fn directional_species_count(&self, target: MajorCladeAnchor) -> u32 {
        let mut sum = 0u32;
        for entry in &self.entries {
            if target.contains_or_equals(entry.anchor) {
                sum = sum.saturating_add(entry.direct_species_count);
            }
        }
        sum
    }

    #[inline]
    fn increment_member(&mut self, anchor: MajorCladeAnchor) {
        self.total_admitted_members = self.total_admitted_members.saturating_add(1);
        for entry in &mut self.entries {
            if entry.anchor.tax_id == anchor.tax_id {
                entry.direct_member_count = entry.direct_member_count.saturating_add(1);
                return;
            }
        }
        self.entries.push(MemberCladeCountEntry {
            anchor,
            direct_member_count: 1,
            direct_species_count: 0,
        });
    }

    #[inline]
    fn increment_species(&mut self, anchor: MajorCladeAnchor) {
        for entry in &mut self.entries {
            if entry.anchor.tax_id == anchor.tax_id {
                entry.direct_species_count = entry.direct_species_count.saturating_add(1);
                return;
            }
        }
        self.entries.push(MemberCladeCountEntry {
            anchor,
            direct_member_count: 0,
            direct_species_count: 1,
        });
    }

    fn finalize_dominant_clade(&mut self) {
        let mut dom: Option<MajorCladeAnchor> = None;
        let mut dom_direct_members = 0u32;
        for entry in &self.entries {
            let better = entry.direct_member_count > dom_direct_members
                || (entry.direct_member_count == dom_direct_members
                    && dom.is_none_or(|d| entry.anchor.tax_id.get() < d.tax_id.get()));
            if better && entry.direct_member_count > 0 {
                dom = Some(entry.anchor);
                dom_direct_members = entry.direct_member_count;
            }
        }
        self.dominant_clade = dom;
        self.has_dominant_member_share = dom.is_some_and(|dom_anchor| {
            self.total_admitted_members > 0
                && u64::from(self.directional_member_count(dom_anchor))
                    .saturating_mul(P1_9_DOMINANT_MEMBER_DEN)
                    >= u64::from(self.total_admitted_members)
                        .saturating_mul(P1_9_DOMINANT_MEMBER_NUM)
        });
    }
}

fn build_chain_member_clade_profile(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    meta_index: &pvault_storage::metadata::MetadataIndex,
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    hits: &[pvault_query::reader::TransitiveClusterHit],
    clade_cache: &mut CladeProjectionCache,
    admitted_taxa_scratch: &mut Vec<TaxId>,
) -> ChainMemberCladeProfile {
    admitted_taxa_scratch.clear();
    let mut profile = ChainMemberCladeProfile::default();
    let cap = usize::from(DEFAULT_MAX_CLUSTERS.get());
    let mut seen_cids: Vec<ClusterId> = Vec::with_capacity(hits.len().min(cap));

    for hit in hits.iter().take(cap) {
        if seen_cids.contains(&hit.cluster_id) {
            continue;
        }
        seen_cids.push(hit.cluster_id);
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        for raw_sid in meta.seq_id_range() {
            let Some(seq_id) = SeqId::new(raw_sid) else {
                continue;
            };
            let Some(raw_tid) = meta_index.species_tax_id_for_seq(seq_id) else {
                continue;
            };
            if let Some(tax) = pvtax {
                let Some(admitted_tid) = clade_cache.admit_sub_order_profile_taxon(tax, raw_tid)
                else {
                    continue;
                };
                admitted_taxa_scratch.push(admitted_tid);
                if let Some(anchor) = clade_cache.resolve_major_clade(tax, admitted_tid) {
                    profile.increment_member(anchor);
                }
            } else if !is_synthetic_or_vector_tax_id(None, raw_tid) {
                admitted_taxa_scratch.push(raw_tid);
            }
        }
    }

    admitted_taxa_scratch.sort_unstable();
    admitted_taxa_scratch.dedup();
    profile.distinct_taxa_count = admitted_taxa_scratch.len();
    if let Some(tax) = pvtax {
        for &tid in admitted_taxa_scratch.iter() {
            if let Some(anchor) = clade_cache.resolve_major_clade(tax, tid) {
                profile.increment_species(anchor);
            }
        }
        profile.finalize_dominant_clade();
    }
    profile
}

fn find_discordant_member_dominant_chains(profiles: &[ChainMemberCladeProfile]) -> Vec<bool> {
    let n = profiles.len();
    let mut discordant = vec![false; n];
    for a in 0..n {
        if !profiles[a].has_dominant_member_share {
            continue;
        }
        let Some(dom_a) = profiles[a].dominant_clade else {
            continue;
        };
        for b in (a + 1)..n {
            if !profiles[b].has_dominant_member_share {
                continue;
            }
            let Some(dom_b) = profiles[b].dominant_clade else {
                continue;
            };
            if !dom_a.is_congruent_with(dom_b) {
                discordant[a] = true;
                discordant[b] = true;
            }
        }
    }
    discordant
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Applies the two-stage `P1-9` deep-family clade-breadth and member-weighted cross-clade
    /// transgenic pairing guard (`INV-P1-9-CLADE-BREADTH-1`) at the single pairing enforcement
    /// point before either `backup_orthologs` or complex pairing diagnostics execute.
    pub(crate) fn apply_p1_9_clade_breadth_pairing_guard(
        self,
        per_unique_chain_hits: &[&[pvault_query::reader::TransitiveClusterHit]],
        shared_pdb_assemblies: &[SharedPdbAssemblyDto],
        valid_indices: &[usize],
        valid_partition: &crate::sibling_assembly::SequenceEquivalencePartition,
        pairing: &mut MultimerPairingWithTaxa,
    ) {
        if pairing.summary.paired_species_count == 0
            || pairing.summary.operon_pair_count > 0
            || per_unique_chain_hits.len() < 2
            || has_full_unique_subunit_pdb_cocomplex(
                shared_pdb_assemblies,
                valid_indices,
                valid_partition,
            )
        {
            return;
        }

        let view = self.reader().index_view();
        let meta_index = self.reader().metadata();
        let pvtax = meta_index.taxonomy().map(std::sync::Arc::as_ref);
        let mut clade_cache = CladeProjectionCache::new(pvtax);
        let mut scratch = Vec::new();
        let mut profiles = Vec::with_capacity(per_unique_chain_hits.len());

        for &hits in per_unique_chain_hits {
            let prof = build_chain_member_clade_profile(
                &view,
                meta_index,
                pvtax,
                hits,
                &mut clade_cache,
                &mut scratch,
            );
            if prof.distinct_taxa_count < P1_9_MIN_DEEP_CHAIN_TAXA {
                return;
            }
            profiles.push(prof);
        }

        let had_paired_taxa = !pairing.paired_tax_ids.is_empty();
        // Stage A: Member-weighted cross-clade transgenic tail rejection when `tax.pvtax` is present.
        if let Some(tax) = pvtax
            && had_paired_taxa
        {
            let discordant = find_discordant_member_dominant_chains(&profiles);
            if discordant.iter().any(|&flag| flag) {
                pairing.paired_tax_ids.retain(|&tid| {
                    let Some(anc) = clade_cache.resolve_major_clade(tax, tid) else {
                        return true;
                    };
                    for (c_idx, prof) in profiles.iter().enumerate() {
                        if !discordant[c_idx] {
                            continue;
                        }
                        let Some(dom_c) = prof.dominant_clade else {
                            continue;
                        };
                        if anc.is_congruent_with(dom_c) {
                            continue;
                        }
                        let dir_mem = prof.directional_member_count(anc);
                        let dir_sp = prof.directional_species_count(anc);
                        let is_minority_member_tail = u64::from(dir_mem)
                            .saturating_mul(P1_9_MINORITY_MEMBER_FRACTION_INV)
                            < u64::from(prof.total_admitted_members);
                        if is_minority_member_tail && dir_sp <= MAX_DISCORDANT_OUTLIER_CLADE_SPECIES
                        {
                            return false;
                        }
                    }
                    true
                });
            }
        }

        // Stage B: Minimum paired-species breadth gate on deep, zero-operon, non-PDB complexes.
        let surviving = if had_paired_taxa {
            pairing.paired_tax_ids.len()
        } else {
            pairing.summary.paired_species_count
        };
        if surviving < P1_9_MIN_DEEP_PAIRED_SPECIES_BREADTH {
            pairing.paired_tax_ids.clear();
            pairing.summary.paired_species_count = 0;
            pairing.summary.operon_pair_count = 0;
            pairing.summary.max_subset_chains_paired = 0;
        } else if had_paired_taxa
            && pairing.paired_tax_ids.len() < pairing.summary.paired_species_count
        {
            pairing.summary.paired_species_count = pairing.paired_tax_ids.len();
        }
    }
}

/// Returns `true` when a cofactor label denotes an O2-labile Fe-S cluster that triggers
/// `FE_S_CLUSTER_O2_LABILE_WARN` (`INV-SEAM-7`, `INV-W2A-FES-3CYS-4` single source of truth).
///
/// Explicitly excludes aerobic mu-oxo-diiron (`FEO`, e.g. RNR R2 / hemerythrin / sMMO), which
/// requires dioxygen rather than being O2-labile.
#[inline]
#[must_use]
pub fn is_o2_labile_fes_hint(raw: &str) -> bool {
    let trimmed = raw.trim();
    if let Some(code) = pvault_core::types::CofactorCode::from_ascii_trimmed(trimmed)
        && code.is_polynuclear_fe_s_cluster()
        && code.as_str() != "FEO"
    {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.contains("radical sam")
        || lower.contains("4fe-4s")
        || lower.contains("3fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("rieske")
}
