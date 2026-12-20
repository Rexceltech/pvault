//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, Template Augmentation,
//! & Stage-5 PDB Novelty (`pvault_audit::multimer`).

mod complex_novelty;
mod pairing_and_cofactors;
mod templates;

pub(crate) use complex_novelty::{
    MAX_WIRE_SHARED_PDB_ASSEMBLIES, assembly_covered_chain_subset,
    find_unbridged_membrane_soluble_chains, reconcile_post_stage2_novelty,
    select_subset_diverse_wire_assemblies,
};
#[cfg(test)]
pub(crate) use complex_novelty::{
    format_homolog_complex_novelty_note, rank_monomer_pdb_novelty_hit_indices,
};
#[cfg(test)]
pub(crate) use pairing_and_cofactors::classify_chain_conflict_compartment_from_summary;
pub(crate) use pairing_and_cofactors::{
    ChainConflictCompartment, VERIFIED_COCOMPLEX_MIN_PCT_ID, classify_chain_conflict_compartment,
};
#[cfg(test)]
pub(crate) use templates::{ClassPdbRepRank, has_all_class_distinct_rank0_stem};
pub(crate) use templates::{
    MultimerClusterPdbAugmentInput, NoveltyCatalogUnionInput, P3dExpChainQuality,
    is_solved_experimental_hit, multimer_hits_already_have_exact_shared_stem,
    parse_experimental_pdb_id_4, parse_pdb_id_4_upper,
};

use super::dto::{ConstructNoveltyStatus, SharedPdbAssemblyDto};
use super::sibling_assembly::ResolvedAssemblyChain;
use pvault_core::types::P3dChainId;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::collections::BTreeMap;

pub(super) const MAX_HOMOMER_EXPANSION_STEMS: usize = 16;
pub(super) const MAX_STEM_PREFIX_CHAINS: u32 = 64;
pub(super) const MAX_CLUSTERS_PER_CLASS_FOR_PDB_JOIN: usize = 16;
pub(super) const MAX_CLUSTER_INTERSECTED_PDBS: usize = 24;
pub(super) const MAX_HOMOMER_AUGMENT_PDBS: usize = 8;
pub(super) const MAX_AUGMENT_EVAL_CIDS_PER_CLASS: usize = 96;
pub(super) const MAX_STEM_ENTITY_EXPANSION_TOP_PDBS: usize = 8;
pub(super) const MAX_P1D_FALLBACK_HITS_PER_CLASS: usize = 24;
pub(super) const MAX_P1D_FALLBACK_STEMS_PER_HIT: usize = 128;
pub(super) const MAX_P1D_FALLBACK_STEMS_PER_CLASS: usize = 512;
pub(super) const MAX_CATALOG_STEMS_FOR_NOVELTY: usize = 6;

/// Same-fold TM-score floor (`Xu & Zhang, 2010, Bioinformatics 26:889-895`) and minimum alignment
/// length for promoting a monomer experimental PDB hit to `HomologTemplateKnown` (`INV-1B-4`).
const MONOMER_NOVELTY_MIN_TM_SCORE: f32 = 0.50;
const MONOMER_NOVELTY_MIN_ALIGNED_LEN: u32 = 30;
/// High-identity twilight-zone short-alignment branch (`Rost, 1999, Protein Eng. 12:85-94`)
/// preserving knottins, defensins, and insulin chains (`INV-1B-4`).
const MONOMER_NOVELTY_SHORT_MIN_ALIGNED_LEN: u32 = 20;
const MONOMER_NOVELTY_SHORT_MIN_PCT_ID: u8 = 50;

/// Strictly non-zero integer query-coverage floor (`cov_query >= 1%`) preventing truncated
/// `0%`-coverage fragments on ultra-long repeats (e.g., 16,384-aa `syn11`) from entering PDB
/// novelty while preserving genuine small-domain hits (`>= 1%`) on large multi-domain proteins
/// (`INV-PR1-NOVELTY-COV-FLOOR-2`).
pub(super) const MIN_PDB_NOVELTY_COV_QUERY: u8 = 1;

/// Returns `true` iff a monomer experimental PDB hit meets the non-zero query-coverage floor
/// (`cov_query >= 1%`) AND either the bidirectional [`crate::solved_tier::SolvedTemplateTier`]
/// `AlreadySolved` bar (`pct_id >= 95 && cov_query >= 80 && cov_target >= 80`), the
/// `Xu & Zhang (2010)` same-fold structural threshold (`tm_score >= 0.50 && aln_len >= 30`), or
/// the `Rost (1999)` high-identity short-alignment threshold (`aln_len >= 20 && pct_id >= 50`).
#[inline]
pub(crate) fn passes_monomer_pdb_novelty_floor(hit: &P3dStructuralSearchHitDto) -> bool {
    if hit.cov_query < MIN_PDB_NOVELTY_COV_QUERY {
        return false;
    }
    let high_id_full_cov = crate::solved_tier::MonomerFullCoverageTier::classify_experimental(
        crate::solved_tier::TemplateCoverageMetrics::from_p3d_hit(hit),
    )
    .is_full_coverage_high_id();
    let same_fold_tm = hit
        .tm_score
        .is_some_and(|tm| tm.is_finite() && tm >= MONOMER_NOVELTY_MIN_TM_SCORE)
        && hit.aln_len >= MONOMER_NOVELTY_MIN_ALIGNED_LEN;
    let high_id_short = hit.aln_len >= MONOMER_NOVELTY_SHORT_MIN_ALIGNED_LEN
        && hit.pct_id_1d >= MONOMER_NOVELTY_SHORT_MIN_PCT_ID;
    high_id_full_cov || same_fold_tm || high_id_short
}

/// Typed Stage-4 paralogous subunit competition finding emitted in `diagnostics::multimer`
/// (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug)]
pub(crate) struct ParalogCompetitionFinding {
    pub(crate) id_lo: u32,
    pub(crate) id_hi: u32,
    pub(crate) hdr_lo: String,
    pub(crate) hdr_hi: String,
    pub(crate) pdb_id: String,
    pub(crate) pdb_chain: String,
    pub(crate) copy_count: usize,
    pub(crate) chain_ids: Vec<u32>,
}

/// Typed Stage-4 monomer/short-peptide PDB assembly outcome emitted in `diagnostics::multimer`
/// (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, Default)]
pub(crate) enum MonomerAssemblyOutcome {
    #[default]
    None,
    AllShortPeptideSkipped {
        note: String,
    },
}

pub(crate) struct PdbNoveltyEvaluation {
    pub(crate) novelty_status: ConstructNoveltyStatus,
    pub(crate) novelty_note: String,
    /// Structured multimer denominator clause preserved for refreshing `novelty_note` after
    /// `reconcile_shared_pdb_assembly_coverage_with_chains` without post-hoc `replacen` surgery.
    pub(crate) homolog_denom_clause: Option<String>,
    pub(crate) shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub(crate) resolved_assembly_chains: BTreeMap<(String, String), ResolvedAssemblyChain>,
    /// Non-wire pre-rebase `cargo_chain`-frame `cov_query` captured strictly before optimistic
    /// Stage-1/Phase-B SP core-span rebasing (`INV-W14B-MTP-ABSTENTION-AND-COVERAGE-PARITY-5`).
    pub(crate) unrebased_cargo_cov_query: BTreeMap<(u32, P3dChainId), u8>,
    pub(crate) paralog_competitions: Vec<ParalogCompetitionFinding>,
    pub(crate) monomer_assembly_outcome: MonomerAssemblyOutcome,
}

/// Closed Stage-4 multimer pairing & compartment diagnostic outcome emitted in
/// `diagnostics::multimer` (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug)]
pub(crate) enum ComplexPairingDiagOutcome {
    MonomerSkipped,
    HomomerSkipped { total_chain_count: usize },
    CompartmentConflictVerifiedPdb { chain_ids: Vec<u32> },
    CompartmentConflictError { chain_ids: Vec<u32> },
    ZeroPairedSpeciesVerifiedPdb,
    ZeroPairedSpeciesUnverified,
    PairedPass,
}

pub(crate) struct ComplexPairingEvaluation {
    pub(crate) compartment_conflict: bool,
    pub(crate) compartment_summary: String,
    pub(crate) paired_species_count: usize,
    pub(crate) operon_pair_count: usize,
    pub(crate) diag_outcome: ComplexPairingDiagOutcome,
}

#[derive(Copy, Clone)]
pub(super) struct MultimerPairingContext<'a> {
    pub(super) vault_name: Option<&'a str>,
    pub(super) vault_depth: crate::chain_eval::VaultDepthClass,
    pub(super) has_paralog_competition: bool,
    pub(super) unique_subunit_count: usize,
    pub(super) total_chain_count: usize,
    pub(super) shared_pdb_assemblies: &'a [SharedPdbAssemblyDto],
    pub(super) valid_indices: &'a [usize],
    pub(super) valid_partition: Option<&'a super::sibling_assembly::SequenceEquivalencePartition>,
}
