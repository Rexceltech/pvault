//! Multimer Taxonomic/Operon Pairing, Compartment Co-Localization, & Stage-5 PDB Novelty
//! (`pvault_query::service::audit::multimer_novelty`).

use super::chain_eval::frames::{
    ResolvedTemplateCatalog, is_low_complexity_sequence,
    is_unmodeled_or_low_complexity_p3d_chain_packed,
    is_unmodeled_or_low_complexity_p3d_chain_with_table,
};
use super::diagnostics::AuditDiagnosticCode;
use super::dto::{
    ChainViabilityDto, CofactorAnnotationDto, ConstructDiagnosticItemDto, ConstructNoveltyStatus,
    PdbSubunitMappingDto, SharedPdbAssemblyDto,
};
use super::sibling_assembly::{
    EntityCandidateChains, ResolvedAssemblyChain, SiblingMatchContext,
    chains_belong_to_same_polymer_entity, select_physically_connected_assembly_chains,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};
use pvault_core::types::{
    ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, MAX_ASSEMBLY1_OPS_PER_ENTRY, P3dChainId,
    RawAssemblyOp, RawChainAssemblyMeta, Residue, SeqHash64, SeqId, StructureSource,
};
use pvault_query::colabfold::{MultimerPairingSummary, ParsedFastaChain, SynthesizedPairedMsa};
use pvault_query::reader::{StructureVaultSearchExt, VaultSearchExt};
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, ChainStructuralHitCsr, hit_raw_accession_source,
    normalize_colabfold_template_id, passes_template_hit_gate, split_colabfold_template_and_chain,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

const MAX_HOMOMER_EXPANSION_STEMS: usize = 16;
const MAX_STEM_PREFIX_CHAINS: u32 = 64;
const MAX_CLUSTERS_PER_CLASS_FOR_PDB_JOIN: usize = 16;
const MAX_CLUSTER_INTERSECTED_PDBS: usize = 24;
const MAX_HOMOMER_AUGMENT_PDBS: usize = 8;
const MAX_AUGMENT_EVAL_CIDS_PER_CLASS: usize = 96;
const MAX_STEM_ENTITY_EXPANSION_TOP_PDBS: usize = 8;
const MAX_P1D_FALLBACK_HITS_PER_CLASS: usize = 24;
const MAX_P1D_FALLBACK_STEMS_PER_HIT: usize = 128;
const MAX_P1D_FALLBACK_STEMS_PER_CLASS: usize = 512;
const MAX_CATALOG_STEMS_FOR_NOVELTY: usize = 6;

/// Same-fold TM-score floor (`Xu & Zhang, 2010, Bioinformatics 26:889-895`) and minimum alignment
/// length for promoting a monomer experimental PDB hit to `HomologComplexKnown` (`INV-1B-4`).
const MONOMER_NOVELTY_MIN_TM_SCORE: f32 = 0.50;
const MONOMER_NOVELTY_MIN_ALIGNED_LEN: u32 = 30;
/// High-identity twilight-zone short-alignment branch (`Rost, 1999, Protein Eng. 12:85-94`)
/// preserving knottins, defensins, and insulin chains (`INV-1B-4`).
const MONOMER_NOVELTY_SHORT_MIN_ALIGNED_LEN: u32 = 20;
const MONOMER_NOVELTY_SHORT_MIN_PCT_ID: u8 = 50;

/// Returns `true` iff a monomer experimental PDB hit meets either the `AlreadySolved` identity/coverage
/// bar (`pct_id >= 85 && cov >= 80`), the `Xu & Zhang (2010)` same-fold structural threshold
/// (`tm_score >= 0.50 && aln_len >= 30`), or the `Rost (1999)` high-identity short-alignment
/// threshold (`aln_len >= 20 && pct_id >= 50`).
#[inline]
pub(crate) fn passes_monomer_pdb_novelty_floor(hit: &P3dStructuralSearchHitDto) -> bool {
    let already_solved = hit.pct_id_1d >= 85 && hit.cov_query >= 80;
    let same_fold_tm = hit.tm_score.is_finite()
        && hit.tm_score >= MONOMER_NOVELTY_MIN_TM_SCORE
        && hit.aln_len >= MONOMER_NOVELTY_MIN_ALIGNED_LEN;
    let high_id_short = hit.aln_len >= MONOMER_NOVELTY_SHORT_MIN_ALIGNED_LEN
        && hit.pct_id_1d >= MONOMER_NOVELTY_SHORT_MIN_PCT_ID;
    already_solved || same_fold_tm || high_id_short
}

pub(super) struct PdbNoveltyEvaluation {
    pub(super) novelty_status: ConstructNoveltyStatus,
    pub(super) novelty_note: String,
    pub(super) shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub(super) resolved_assembly_chains: BTreeMap<(String, String), ResolvedAssemblyChain>,
    pub(super) paralog_competition_diagnostics: Vec<ConstructDiagnosticItemDto>,
    pub(super) monomer_assembly_diagnostics: Vec<ConstructDiagnosticItemDto>,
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
    pub(super) unique_subunit_count: usize,
    pub(super) total_chain_count: usize,
}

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
    let vault_scope = ctx
        .vault_name
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map_or_else(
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

fn format_multimer_compartment_conflict_message(
    chains: &[ChainViabilityDto],
) -> Option<(String, Vec<u32>)> {
    let mut intra_ids = Vec::new();
    let mut extra_ids = Vec::new();
    for chain in chains {
        match classify_chain_conflict_compartment(chain) {
            ChainConflictCompartment::PureIntracellular => intra_ids.push(chain.chain_id),
            ChainConflictCompartment::PureExtracellular => extra_ids.push(chain.chain_id),
            ChainConflictCompartment::Abstain => {}
        }
    }
    if intra_ids.is_empty() || extra_ids.is_empty() {
        return None;
    }
    let intra_label = super::diagnostics::complex_buffer::format_offending_chain_ids(&intra_ids);
    let extra_label = super::diagnostics::complex_buffer::format_offending_chain_ids(&extra_ids);
    let mut chain_ids = intra_ids;
    chain_ids.extend(extra_ids);
    chain_ids.sort_unstable();
    chain_ids.dedup();
    Some((
        format!(
            "Compartment mismatch across chains (intracellular: {intra_label} vs. secreted/extracellular: {extra_label}); verify biological co-localization."
        ),
        chain_ids,
    ))
}

fn emit_multimer_pairing_and_compartment_outcome(
    chains: &[ChainViabilityDto],
    summary: MultimerPairingSummary,
    ctx: MultimerPairingContext<'_>,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) -> ComplexPairingEvaluation {
    let paired_species_count = summary.paired_species_count;
    let operon_pair_count = summary.operon_pair_count;
    if let Some((msg, chain_ids)) = format_multimer_compartment_conflict_message(chains) {
        diagnostics.push(
            ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Error,
                ConstructDiagnosticCategory::MultimerCoEvolution,
                AuditDiagnosticCode::MultimerCompartmentConflict,
                msg.clone(),
            )
            .with_chain_ids(chain_ids)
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
        let has_partial_subset = ctx.unique_subunit_count >= 3
            && summary.max_subset_chains_paired >= 2
            && usize::from(summary.max_subset_chains_paired) < ctx.unique_subunit_count;
        let (msg, remediation) = format_zero_paired_species_prose(summary, ctx);
        let severity = if has_partial_subset {
            ConstructDiagnosticSeverity::Info
        } else {
            ConstructDiagnosticSeverity::Warning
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

/// Classifies a chain into a pure conflict macro-compartment using curated/consensus
/// `compartment_hints` first, falling back to first-principles biophysical indicators
/// (`SP || >= 2 non-CXXC 3D disulfides` vs. `!SP && tm_helices == 0 && non_cxxc_disulfides == 0`)
/// strictly when `compartment_hints` is empty (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
#[must_use]
pub(crate) fn classify_chain_conflict_compartment(
    chain: &ChainViabilityDto,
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
            crate::linkers_orthologs::CompartmentHintClass::Empty
            | crate::linkers_orthologs::CompartmentHintClass::MembraneOrSecretoryOrganelle
            | crate::linkers_orthologs::CompartmentHintClass::MixedOrUnknown => {
                ChainConflictCompartment::Abstain
            }
        };
    }

    if chain.tm_helices > 0 {
        return ChainConflictCompartment::Abstain;
    }
    let Some(surf) = chain.surface_audit.as_ref() else {
        // Without a 3D structure to verify disulfides, 0 observed 3D disulfides is missing data
        // rather than proof of an intracellular disulfide-free fold (`INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`).
        return if chain.has_signal_peptide {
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
    if chain.has_signal_peptide || total_oxidizing_disulfides >= 2 {
        ChainConflictCompartment::PureExtracellular
    } else if !chain.has_signal_peptide && chain.tm_helices == 0 && total_oxidizing_disulfides == 0
    {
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
    /// Augments per-chain structural hits on multimer constructs using the `.p3djoin` v10 inverted
    /// `ClusterId -> PDB` CSR so co-complex assemblies are discovered across all query chains even
    /// when truncated per-chain top-K buffers drop shared PDBs (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
    pub(super) fn augment_multimer_hits_with_cluster_pdb_intersection(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        chains: &[ParsedFastaChain],
        chain_modes: &[super::chain_eval::ChainAuditExecutionMode],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_hits: &mut ChainStructuralHitCsr,
    ) {
        let valid_indices: Vec<usize> = (0..chains.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(super::chain_eval::ChainAuditExecutionMode::FullProtein)
                    == super::chain_eval::ChainAuditExecutionMode::FullProtein
            })
            .collect();
        if valid_indices.len() < 2 {
            return;
        }
        let valid_chains: Vec<ParsedFastaChain> = valid_indices
            .iter()
            .map(|&idx| chains[idx].clone())
            .collect();
        let (sub_classes, _) = build_query_equivalence_classes(&valid_chains, valid_chains.len());
        let classes: Vec<Vec<usize>> = sub_classes
            .into_iter()
            .map(|cls| {
                cls.chain_indices
                    .into_iter()
                    .map(|sub_i| valid_indices[sub_i])
                    .collect()
            })
            .collect();
        if classes.is_empty() {
            return;
        }

        let mut class_pdb_maps: Vec<BTreeMap<[u8; 4], P3dChainId>> = classes
            .iter()
            .map(|c_indices| {
                let rep_idx = c_indices[0];
                collect_class_experimental_pdb_map(
                    self,
                    p3d,
                    &chains[rep_idx],
                    c_indices,
                    primary_clusters,
                    per_chain_hits.hits_for_chain(rep_idx),
                )
            })
            .collect();

        // INV-D3-P1D-MULTIMER-FALLBACK-2: zero-overhead fast path; fall back to `.p3d.p1d`
        // sequence homology + `BySeqHash` expansion strictly when `.p3djoin` + direct hits
        // yield 0 shared experimental PDB stems (e.g., humanized/engineered antibodies or
        // synthetic binders whose chains do not share a single UniProt cluster).
        let needs_p1d_fallback = if classes.len() >= 2 {
            !has_any_shared_pdb_stem(&class_pdb_maps)
        } else {
            class_pdb_maps.first().is_some_and(BTreeMap::is_empty)
        };
        if needs_p1d_fallback {
            augment_class_pdb_maps_with_p1d_fallback(p3d, chains, &classes, &mut class_pdb_maps);
        }

        let existing_cids_per_class: Vec<BTreeSet<u32>> = classes
            .iter()
            .map(|c_indices| {
                per_chain_hits
                    .hits_for_chain(c_indices[0])
                    .iter()
                    .map(|h| h.chain_id)
                    .collect()
            })
            .collect();

        let proposed_cids: Vec<Vec<P3dChainId>> = if classes.len() >= 2 {
            select_heteromer_augment_cids(p3d, &classes, &class_pdb_maps, &existing_cids_per_class)
        } else {
            let required_copies = u16::try_from(valid_indices.len()).unwrap_or(u16::MAX);
            vec![select_homomer_augment_cids(
                p3d,
                required_copies,
                &class_pdb_maps[0],
                &existing_cids_per_class[0],
            )]
        };

        let mut extra_hits_per_class: Vec<Vec<P3dStructuralSearchHitDto>> =
            Vec::with_capacity(classes.len());
        let mut any_added = false;
        for (u, cids) in proposed_cids.iter().enumerate() {
            if cids.is_empty() {
                extra_hits_per_class.push(Vec::new());
                continue;
            }
            let rep_idx = classes[u][0];
            let evaluated: Vec<P3dStructuralSearchHitDto> = p3d
                .evaluate_direct_template_candidates_with_3di(&chains[rep_idx].residues, None, cids)
                .into_iter()
                .filter(passes_template_hit_gate)
                .collect();
            if !evaluated.is_empty() {
                any_added = true;
            }
            extra_hits_per_class.push(evaluated);
        }
        if any_added {
            merge_extra_class_hits_into_csr(
                chains.len(),
                &classes,
                &extra_hits_per_class,
                per_chain_hits,
            );
        }
    }

    /// Unions experimental `.p3d` templates resolved in Phase A (`ResolvedTemplateCatalog`) into
    /// `per_chain_hits` before Stage-5 PDB novelty evaluation (`INV-W4C-TEMPLATE-CATALOG-3`):
    /// - Monomers: evaluates missing catalog experimental chains (always retaining `primary_exp_cid`)
    ///   and ranks merged hits so high-identity full-coverage experimental structures (`2SRC_A`)
    ///   strictly outrank lower-identity homologs (`3VS2`).
    /// - Multimers: unconditionally admits every valid chain's `primary_exp_cid` 4-char PDB stem in
    ///   canonical ascending `[u8; 4]` order (FASTA permutation invariant), fills remaining slots up
    ///   to `MAX_CATALOG_STEMS_FOR_NOVELTY` by cross-class coverage and assembly quality, expands
    ///   unique-entity sibling chains (`1N8Z_A` + `1N8Z_B`) into every class pool, evaluates missing
    ///   `cid`s, merges into `per_chain_hits`, and boosts shared quaternary hits.
    pub(crate) fn union_resolved_template_catalog_into_novelty_hits(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        cargo_chains: &[ParsedFastaChain],
        chain_modes: &[super::chain_eval::ChainAuditExecutionMode],
        catalog: &ResolvedTemplateCatalog,
        per_chain_hits: &ChainStructuralHitCsr,
    ) -> Option<ChainStructuralHitCsr> {
        let valid_indices: Vec<usize> = (0..cargo_chains.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(super::chain_eval::ChainAuditExecutionMode::FullProtein)
                    == super::chain_eval::ChainAuditExecutionMode::FullProtein
                    && !is_low_complexity_sequence(&cargo_chains[idx].residues)
            })
            .collect();
        if valid_indices.is_empty() {
            return None;
        }
        if valid_indices.len() == 1 {
            return union_monomer_catalog_hits(
                p3d,
                cargo_chains,
                valid_indices[0],
                catalog,
                per_chain_hits,
            );
        }
        union_multimer_catalog_hits(p3d, cargo_chains, &valid_indices, catalog, per_chain_hits)
    }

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

    pub(crate) fn emit_classified_cofactor_diagnostics(
        all_annotations: &[CofactorAnnotationDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) {
        let buckets = partition_cofactor_buckets(all_annotations);

        if !buckets.fes_labels.is_empty() {
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Warning,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::FeSClusterO2LabileWarn,
                    format!(
                        "O2-labile iron-sulfur / Radical SAM prosthetic cofactor(s) detected: {}.",
                        buckets.fes_labels.join(", ")
                    ),
                )
                .with_chain_ids(buckets.fes_chain_ids.clone())
                .with_remediation(
                    "Supplement expression media with Fe2+/S2- (ferric ammonium citrate + L-cysteine), co-express isc/suf Fe-S assembly operons, and purify under reducing/anaerobic conditions (never use oxidizing SHuffle/Origami strains).",
                ),
            );
        }
        if !buckets.prosthetic.is_empty() {
            let message = buckets.prosthetic.format_message(
                "Structurally coordinated prosthetic metal / redox cofactor(s) verified",
                "Prosthetic metal / redox cofactor candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::CofactorSupplementationHint,
                    message,
                )
                .with_chain_ids(buckets.prosthetic.chain_ids.clone())
                .with_remediation(
                    "Supplement expression media and lysis/purification buffers with the required prosthetic metal ions or tight redox cofactors (omit EDTA for metalloproteins).",
                ),
            );
        }
        if !buckets.folding.is_empty() {
            let message = buckets.folding.format_message(
                "3D-verified folding-essential ligand(s) detected",
                "Folding-essential ligand candidate(s) detected (1D motif/Pfam, unverified in 3D)",
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::CofactorBufferStabilityHint,
                    message,
                )
                .with_chain_ids(buckets.folding.chain_ids.clone())
                .with_remediation(
                    "Include required fold-stabilizing divalent cations (e.g., 1-5 mM Mg2+/Mn2+/Ca2+, omitting EDTA) or tight nucleotide stabilizers (e.g., GDP/GTP) in lysis and purification buffers.",
                ),
            );
        }
        if !buckets.substrate.is_empty() {
            let message = buckets.substrate.format_message(
                "3D-observed reversible catalytic substrate / co-substrate(s)",
                "Reversible catalytic substrate / co-substrate motif(s) (unverified in 3D)",
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::ChemicalLiability,
                    AuditDiagnosticCode::CofactorSubstrateNote,
                    message,
                )
                .with_chain_ids(buckets.substrate.chain_ids.clone())
                .with_remediation(
                    "Assay and co-crystallization reference only; reversible catalytic substrates do NOT require expression-media supplementation.",
                ),
            );
        }
        if buckets.has_only_small_molecule_ligands() {
            emit_small_molecule_ligand_diagnostic(&buckets.small_molecule, diagnostics);
        }
    }

    pub(super) fn collect_complex_cofactors(
        chains: &[ChainViabilityDto],
        diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
    ) -> Vec<CofactorAnnotationDto> {
        let mut all_annotations: Vec<CofactorAnnotationDto> = Vec::new();
        for c in chains {
            for ann in &c.cofactors {
                let mut attributed = ann.clone();
                attributed.chain_ids = vec![c.chain_id];
                super::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical(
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
        Self::emit_classified_cofactor_diagnostics(&all_annotations, diagnostics);
        all_annotations
    }

    /// Evaluates Stage-5 PDB novelty strictly over the non-`NucleotideLikeShortCircuit` valid
    /// protein chain subset while preserving each valid chain's original 1-based `chain_id`
    /// across `PdbSubunitMappingDto.query_chain_id`, `PARALOGOUS_SUBUNIT_COMPETITION`, and
    /// monomer assembly diagnostics (`INV-AUDIT-SHORT-CIRCUIT-5`).
    pub(super) fn evaluate_stage5_pdb_novelty_for_valid_chains(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        chain_modes: &[super::chain_eval::ChainAuditExecutionMode],
    ) -> PdbNoveltyEvaluation {
        let valid_indices: Vec<usize> = (0..parsed_chains.len())
            .filter(|&idx| {
                chain_modes
                    .get(idx)
                    .copied()
                    .unwrap_or(super::chain_eval::ChainAuditExecutionMode::FullProtein)
                    .is_valid_protein()
            })
            .collect();
        if valid_indices.is_empty() {
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::None,
                novelty_note: String::new(),
                shared_pdb_assemblies: Vec::new(),
                resolved_assembly_chains: BTreeMap::new(),
                paralog_competition_diagnostics: Vec::new(),
                monomer_assembly_diagnostics: Vec::new(),
            };
        }
        let all_short_peptide = valid_indices.iter().all(|&idx| {
            chain_modes.get(idx).copied()
                == Some(super::chain_eval::ChainAuditExecutionMode::ShortPeptide1dOnly)
        });
        if all_short_peptide {
            let note = format!(
                "All {} protein chain(s) are shorter than the {}-aa syncmer seed threshold on a large unfiltered vault; experimental PDB structural novelty search skipped.",
                valid_indices.len(),
                pvault_core::search::SYNCMER_BYPASS_QUERY_LEN,
            );
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::None,
                novelty_note: note.clone(),
                shared_pdb_assemblies: Vec::new(),
                resolved_assembly_chains: BTreeMap::new(),
                paralog_competition_diagnostics: Vec::new(),
                monomer_assembly_diagnostics: vec![ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Skipped,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    AuditDiagnosticCode::PdbNoveltySkipped,
                    note,
                )],
            };
        }
        if valid_indices.len() == parsed_chains.len() {
            return Self::evaluate_stage5_pdb_novelty(parsed_chains, per_chain_hits, p3d_opt);
        }
        let sub_chains: Vec<ParsedFastaChain> = valid_indices
            .iter()
            .map(|&idx| parsed_chains[idx].clone())
            .collect();
        let orig_chain_ids: Vec<u32> = valid_indices
            .iter()
            .map(|&orig_idx| u32::try_from(orig_idx.saturating_add(1)).unwrap_or(1))
            .collect();
        let mut sub_hits =
            pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(
                valid_indices.len(),
            );
        for &idx in &valid_indices {
            sub_hits.push_chain_hits(per_chain_hits.hits_for_chain(idx).to_vec());
        }
        Self::evaluate_stage5_pdb_novelty_with_chain_ids(
            &sub_chains,
            &sub_hits,
            p3d_opt,
            Some(&orig_chain_ids),
        )
    }

    pub(super) fn evaluate_stage5_pdb_novelty(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> PdbNoveltyEvaluation {
        Self::evaluate_stage5_pdb_novelty_with_chain_ids(
            parsed_chains,
            per_chain_hits,
            p3d_opt,
            None,
        )
    }

    fn evaluate_stage5_pdb_novelty_with_chain_ids(
        parsed_chains: &[ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        orig_chain_ids: Option<&[u32]>,
    ) -> PdbNoveltyEvaluation {
        let num_chains = parsed_chains.len().max(per_chain_hits.num_chains());
        if num_chains <= 1 {
            let monomer_chain_id = resolve_orig_chain_id(orig_chain_ids, 0);
            return Self::evaluate_monomer_pdb_novelty(
                parsed_chains,
                per_chain_hits.hits_for_chain(0),
                p3d_opt,
                monomer_chain_id,
            );
        }
        let BipartiteAssembliesOutcome {
            shared,
            resolved_assembly_chains,
            paralog_competition_diagnostics,
        } = collect_bipartite_shared_pdb_assemblies(
            parsed_chains,
            per_chain_hits,
            p3d_opt,
            orig_chain_ids,
        );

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
                let id_prefix = if min_pct_id_1d == 100 { "" } else { ">= " };
                let cov_prefix = if min_cov_query == 100 { "" } else { ">= " };
                PdbNoveltyEvaluation {
                    novelty_status: ConstructNoveltyStatus::AlreadySolved,
                    novelty_note: format!(
                        "Experimental PDB co-complex {} already spans all {} chains at {id_prefix}{min_pct_id_1d}% sequence identity ({cov_prefix}{min_cov_query}% query coverage).",
                        top.pdb_id, num_chains
                    ),
                    shared_pdb_assemblies: shared,
                    resolved_assembly_chains,
                    paralog_competition_diagnostics,
                    monomer_assembly_diagnostics: Vec::new(),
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
                    resolved_assembly_chains,
                    paralog_competition_diagnostics,
                    monomer_assembly_diagnostics: Vec::new(),
                }
            }
        } else {
            PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelComplex,
                novelty_note:
                    "No shared experimental PDB assembly spans multiple query chains (novel quaternary interface candidate)."
                        .to_owned(),
                shared_pdb_assemblies: shared,
                resolved_assembly_chains,
                paralog_competition_diagnostics,
                monomer_assembly_diagnostics: Vec::new(),
            }
        }
    }

    fn classify_monomer_pdb_novelty(
        parsed_chains: &[ParsedFastaChain],
        assemblies: Vec<SharedPdbAssemblyDto>,
        top_hit_cid: Option<P3dChainId>,
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        monomer_chain_id: u32,
    ) -> PdbNoveltyEvaluation {
        let Some(top) = assemblies.first() else {
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::NovelMonomer,
                novelty_note: "No close experimental PDB template found in .p3d structure vault."
                    .to_owned(),
                shared_pdb_assemblies: assemblies,
                resolved_assembly_chains: BTreeMap::new(),
                paralog_competition_diagnostics: Vec::new(),
                monomer_assembly_diagnostics: Vec::new(),
            };
        };
        if top.max_pct_id_1d >= 85 && top.max_cov_query >= 80 {
            let monomer_assembly_diagnostics = build_monomer_native_homooligomer_diagnostic(
                parsed_chains,
                top,
                top_hit_cid,
                p3d_opt,
                monomer_chain_id,
            )
            .into_iter()
            .collect();
            let novelty_note = format!(
                "Experimental PDB structure {} already covers monomer at {}% sequence identity ({}% query coverage).",
                top.pdb_id, top.max_pct_id_1d, top.max_cov_query
            );
            return PdbNoveltyEvaluation {
                novelty_status: ConstructNoveltyStatus::AlreadySolved,
                novelty_note,
                shared_pdb_assemblies: assemblies,
                resolved_assembly_chains: BTreeMap::new(),
                paralog_competition_diagnostics: Vec::new(),
                monomer_assembly_diagnostics,
            };
        }
        let novelty_note = if top.max_pct_id_1d >= 85 {
            format!(
                "Experimental PDB template {} covers partial domain ({}% query coverage at {}% sequence identity; unmodeled domains/regions remain novel).",
                top.pdb_id, top.max_cov_query, top.max_pct_id_1d
            )
        } else {
            format!(
                "Homologous experimental PDB template {} available ({}% sequence identity, {}% query coverage).",
                top.pdb_id, top.max_pct_id_1d, top.max_cov_query
            )
        };
        PdbNoveltyEvaluation {
            novelty_status: ConstructNoveltyStatus::HomologComplexKnown,
            novelty_note,
            shared_pdb_assemblies: assemblies,
            resolved_assembly_chains: BTreeMap::new(),
            paralog_competition_diagnostics: Vec::new(),
            monomer_assembly_diagnostics: Vec::new(),
        }
    }

    fn evaluate_monomer_pdb_novelty(
        parsed_chains: &[ParsedFastaChain],
        hits: &[P3dStructuralSearchHitDto],
        p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
        monomer_chain_id: u32,
    ) -> PdbNoveltyEvaluation {
        let query_low_complexity = parsed_chains
            .first()
            .is_some_and(|c| is_low_complexity_sequence(&c.residues));
        let mut assemblies = Vec::new();
        let mut top_hit_cid: Option<P3dChainId> = None;
        for hit in hits {
            if query_low_complexity || !passes_monomer_pdb_novelty_floor(hit) {
                continue;
            }
            if let Some(p3d) = p3d_opt
                && let Some(cid) = P3dChainId::new(hit.chain_id)
                && is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid)
            {
                continue;
            }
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
            if assemblies.is_empty() {
                top_hit_cid = P3dChainId::new(hit.chain_id);
            }
            assemblies.push(SharedPdbAssemblyDto {
                pdb_id,
                subunit_mappings: vec![PdbSubunitMappingDto {
                    query_chain_id: monomer_chain_id,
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
        Self::classify_monomer_pdb_novelty(
            parsed_chains,
            assemblies,
            top_hit_cid,
            p3d_opt,
            monomer_chain_id,
        )
    }
}

#[derive(Default)]
struct CofactorClassBucket<'a> {
    verified_labels: Vec<&'a str>,
    candidate_labels: Vec<&'a str>,
    chain_ids: Vec<u32>,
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
    fn push(&mut self, label: &'a str, verified_3d: bool, chain_ids: &[u32]) {
        if verified_3d {
            self.verified_labels.push(label);
        } else {
            self.candidate_labels.push(label);
        }
        extend_unique_sorted_chain_ids(&mut self.chain_ids, chain_ids);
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
                } else {
                    b.prosthetic
                        .push(&ann.label, ann.verified_3d, &ann.chain_ids);
                }
            }
            CofactorClass::FoldingEssentialLigand => {
                b.folding.push(&ann.label, ann.verified_3d, &ann.chain_ids);
            }
            CofactorClass::ReversibleCatalyticSubstrate => {
                b.substrate
                    .push(&ann.label, ann.verified_3d, &ann.chain_ids);
            }
            CofactorClass::SmallMoleculeLigandOrInhibitor => {
                b.small_molecule
                    .push(&ann.label, ann.verified_3d, &ann.chain_ids);
            }
        }
    }
    b
}

/// Returns `true` when a cofactor label denotes an O2-labile Fe-S cluster that triggers
/// `FE_S_CLUSTER_O2_LABILE_WARN` (`INV-SEAM-7` single source of truth).
#[inline]
#[must_use]
pub fn is_o2_labile_fes_hint(raw: &str) -> bool {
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

fn resolve_authoritative_monomer_assembly1_meta(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    top_cid: P3dChainId,
) -> Option<RawChainAssemblyMeta> {
    let direct = p3d.chain_assembly_meta(top_cid)?;
    if !direct.has_assembly1_meta() {
        return None;
    }
    if direct.in_assembly1() {
        return Some(direct);
    }
    let mut match_ctx = SiblingMatchContext::default();
    for (_, sib_cid, _) in enumerate_stem_prefix_chains(p3d, pdb_id) {
        if sib_cid == top_cid {
            continue;
        }
        if let Some(sib_meta) = p3d.chain_assembly_meta(sib_cid)
            && sib_meta.has_assembly1_meta()
            && sib_meta.in_assembly1()
            && chains_belong_to_same_polymer_entity(p3d, top_cid, sib_cid, &mut match_ctx)
        {
            return Some(sib_meta);
        }
    }
    None
}

fn format_homomer_stoichiometry_noun(copies: u16) -> String {
    match copies {
        2 => "homodimer".to_owned(),
        3 => "homotrimer".to_owned(),
        4 => "homotetramer".to_owned(),
        5 => "homopentamer".to_owned(),
        6 => "homohexamer".to_owned(),
        8 => "homo-octamer".to_owned(),
        n => format!("{n}-mer homo-oligomer"),
    }
}

#[inline]
fn resolve_orig_chain_id(orig_chain_ids: Option<&[u32]>, sub_idx: usize) -> u32 {
    orig_chain_ids
        .and_then(|ids| ids.get(sub_idx).copied())
        .unwrap_or_else(|| u32::try_from(sub_idx.saturating_add(1)).unwrap_or(1))
}

fn build_monomer_native_homooligomer_diagnostic(
    parsed_chains: &[ParsedFastaChain],
    top: &SharedPdbAssemblyDto,
    top_hit_cid: Option<P3dChainId>,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    monomer_chain_id: u32,
) -> Option<ConstructDiagnosticItemDto> {
    let (Some(p3d), Some(top_cid)) = (p3d_opt, top_hit_cid) else {
        return None;
    };
    let meta = resolve_authoritative_monomer_assembly1_meta(p3d, &top.pdb_id, top_cid)?;
    if meta.assembly1_homomer_copies < 2 {
        return None;
    }
    let copies = meta.assembly1_homomer_copies;
    let total = meta.assembly1_total_chains.max(copies);
    let template_label = top.subunit_mappings.first().map_or_else(
        || top.pdb_id.clone(),
        |m| format!("{}_{}", top.pdb_id, m.pdb_chain),
    );
    let header = parsed_chains
        .first()
        .map_or_else(|| format!("Chain {monomer_chain_id}"), |c| c.header.clone());
    let (message, remediation) = if total == copies {
        let noun = format_homomer_stoichiometry_noun(copies);
        (
            format!(
                "Experimental template {template_label} is a biological {noun} (Assembly 1 stoichiometry = {copies} identical copies); monomer audit leaves surface patches unmasked."
            ),
            format!(
                "Consider auditing this construct as a {copies}-chain homo-oligomer to enable homomeric 3D interface masking (quaternary_interface_mask) and avoid flagging buried oligomerization interfaces as aggregation-prone surface patches."
            ),
        )
    } else {
        (
            format!(
                "Experimental template {template_label} contains {copies} copies of this subunit within a {total}-chain biological assembly (Assembly 1); monomer audit leaves surface patches unmasked."
            ),
            format!(
                "Consider auditing this construct with its oligomeric partners ({copies} copies / {total}-chain assembly) to enable quaternary 3D interface masking (quaternary_interface_mask) and avoid flagging buried oligomerization interfaces as aggregation-prone surface patches."
            ),
        )
    };
    let mut diag = ConstructDiagnosticItemDto::for_complex(
        ConstructDiagnosticSeverity::Info,
        ConstructDiagnosticCategory::StructuralNovelty,
        AuditDiagnosticCode::PdbNativeHomooligomerInfo,
        message,
    )
    .with_remediation(remediation);
    diag.chain_id = Some(monomer_chain_id);
    diag.chain_header = Some(header);
    Some(diag)
}

#[derive(Clone, Debug)]
struct StemChainRecord {
    resolved: Option<ResolvedAssemblyChain>,
    accession: String,
    proximity_rank: u16,
}

struct StemPolymerEntity {
    pdb_chains: BTreeMap<String, StemChainRecord>,
    class_best: BTreeMap<usize, HitAlignmentSummary>,
    chain_best: BTreeMap<usize, HitAlignmentSummary>,
}

impl StemPolymerEntity {
    fn new() -> Self {
        Self {
            pdb_chains: BTreeMap::new(),
            class_best: BTreeMap::new(),
            chain_best: BTreeMap::new(),
        }
    }

    fn canonical_seed(&self) -> (String, Option<P3dChainId>) {
        self.pdb_chains
            .iter()
            .find_map(|(ch, rec)| {
                rec.resolved
                    .filter(|rc| rc.se3_op.is_none())
                    .map(|rc| (ch.clone(), Some(rc.source_cid)))
            })
            .or_else(|| {
                self.pdb_chains
                    .iter()
                    .find_map(|(ch, rec)| rec.resolved.map(|rc| (ch.clone(), Some(rc.source_cid))))
            })
            .or_else(|| self.pdb_chains.keys().next().map(|ch| (ch.clone(), None)))
            .unwrap_or_default()
    }

    fn merge_from(&mut self, other: Self) {
        for (pdb_chain, rec) in other.pdb_chains {
            self.pdb_chains
                .entry(pdb_chain)
                .and_modify(|cur| {
                    if cur.resolved.is_none()
                        || (cur.resolved.is_some_and(|rc| rc.se3_op.is_some())
                            && rec.resolved.is_some_and(|rc| rc.se3_op.is_none()))
                    {
                        cur.resolved = rec.resolved;
                        cur.proximity_rank = rec.proximity_rank;
                    }
                })
                .or_insert(rec);
        }
        for (u, summary) in other.class_best {
            let mut slot = self.class_best.remove(&u);
            upsert_best_hit(&mut slot, summary);
            if let Some(best) = slot {
                self.class_best.insert(u, best);
            }
        }
        for (c_idx, summary) in other.chain_best {
            let mut slot = self.chain_best.remove(&c_idx);
            upsert_best_hit(&mut slot, summary);
            if let Some(best) = slot {
                self.chain_best.insert(c_idx, best);
            }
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

fn resolve_hit_entity_key(
    hit: &P3dStructuralSearchHitDto,
    pdb_chain: &str,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    stem_entities: &mut BTreeMap<PolymerEntityKey, StemPolymerEntity>,
) -> PolymerEntityKey {
    let cid_opt = P3dChainId::new(hit.chain_id);
    let key = if let Some(p3d) = p3d_opt
        && let Some(cid) = cid_opt
        && let Some(entry) = p3d.index_view().chain_entry(cid)
        && entry.span_len > 0
        && SeqHash64::from_raw(entry.seq_hash64).is_some()
    {
        PolymerEntityKey::SeqHash {
            seq_hash64: entry.seq_hash64,
            span_len: entry.span_len,
        }
    } else {
        PolymerEntityKey::PdbChain(pdb_chain.to_owned())
    };
    let ent = stem_entities
        .entry(key.clone())
        .or_insert_with(StemPolymerEntity::new);
    let resolved_opt = cid_opt.map(ResolvedAssemblyChain::stored);
    ent.pdb_chains
        .entry(pdb_chain.to_owned())
        .and_modify(|cur| {
            if cur.resolved.is_none() {
                cur.resolved = resolved_opt;
            }
        })
        .or_insert_with(|| StemChainRecord {
            resolved: resolved_opt,
            accession: hit.accession.clone(),
            proximity_rank: 0,
        });
    key
}

fn parse_experimental_pdb_id_4(raw_acc: &str, chain_id: u32) -> Option<[u8; 4]> {
    if raw_acc.is_empty()
        || raw_acc
            .get(..3)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("AF-"))
    {
        return None;
    }
    let (stem, _) = split_colabfold_template_and_chain(raw_acc, chain_id);
    let bytes = stem.as_bytes();
    if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([
        bytes[0].to_ascii_uppercase(),
        bytes[1].to_ascii_uppercase(),
        bytes[2].to_ascii_uppercase(),
        bytes[3].to_ascii_uppercase(),
    ])
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ClassPdbRepRank {
    cluster_rank: u16,
    inv_in_assembly1: core::cmp::Reverse<bool>,
    inv_span_len: core::cmp::Reverse<u16>,
    resolution_nulls_last: u16,
    chain_id: u32,
}

fn upsert_class_pdb_rep(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    packed_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    map: &mut BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)>,
    pdb_id: [u8; 4],
    cid: P3dChainId,
    cluster_rank: u16,
) {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let c_idx = cid.get() as usize;
    if !soa
        .source(c_idx)
        .is_some_and(StructureSource::is_experimental)
    {
        return;
    }
    let in_asm1 = soa
        .chain_assembly_meta(c_idx)
        .is_some_and(RawChainAssemblyMeta::in_assembly1);
    let span_len = view.chains().get(c_idx).map_or(0, |c| c.span_len);
    let res_nulls_last = soa.resolution(c_idx).map_or(
        u16::MAX,
        pvault_core::types::ExperimentalResolution::hundredths,
    );
    let rank = ClassPdbRepRank {
        cluster_rank,
        inv_in_assembly1: core::cmp::Reverse(in_asm1),
        inv_span_len: core::cmp::Reverse(span_len),
        resolution_nulls_last: res_nulls_last,
        chain_id: cid.get(),
    };
    if let Some(&(cur_rank, _)) = map.get(&pdb_id)
        && rank >= cur_rank
    {
        return;
    }
    if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table, cid) {
        return;
    }
    map.insert(pdb_id, (rank, cid));
}

fn collect_class_experimental_pdb_map<S: VaultStorage>(
    svc: crate::AuditSvc<'_, S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    rep_chain: &ParsedFastaChain,
    chain_indices: &[usize],
    primary_clusters: &ChainClusterHitCsr,
    existing_hits: &[P3dStructuralSearchHitDto],
) -> BTreeMap<[u8; 4], P3dChainId> {
    let packed_table = p3d.packed_residue_table();
    let mut ranked: BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> = BTreeMap::new();
    for hit in existing_hits {
        if let Some(cid) = P3dChainId::new(hit.chain_id)
            && let Some(pdb_id) =
                parse_experimental_pdb_id_4(hit_raw_accession_source(hit), hit.chain_id)
        {
            upsert_class_pdb_rep(p3d, packed_table.as_ref(), &mut ranked, pdb_id, cid, 0);
        }
    }
    let q_hash = SeqHash64::compute(&rep_chain.residues);
    for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(q_hash)) {
        if let Some(sid) = SeqId::new(cid.get())
            && let Ok(acc) = p3d.metadata().get_accession(sid)
            && let Some(pdb_id) = parse_experimental_pdb_id_4(&acc, cid.get())
        {
            upsert_class_pdb_rep(p3d, packed_table.as_ref(), &mut ranked, pdb_id, cid, 0);
        }
    }
    for &c_idx in chain_indices {
        for (rank_idx, hit) in primary_clusters
            .hits_for_chain(c_idx)
            .iter()
            .enumerate()
            .take(MAX_CLUSTERS_PER_CLASS_FOR_PDB_JOIN)
        {
            let admitted = (rank_idx == 0 && hit.pct_id_to_query >= 20)
                || (hit.pct_id_to_query >= 25 && hit.cov_query >= 30);
            if !admitted {
                continue;
            }
            let c_rank = u16::try_from(rank_idx.saturating_add(1)).unwrap_or(u16::MAX);
            for raw_entry in svc.cluster_pdb_entries(hit.cluster_id) {
                if let Some(cid) = raw_entry.chain_id() {
                    upsert_class_pdb_rep(
                        p3d,
                        packed_table.as_ref(),
                        &mut ranked,
                        raw_entry.pdb_id,
                        cid,
                        c_rank,
                    );
                }
            }
        }
    }
    ranked
        .into_iter()
        .map(|(pdb_id, (_, cid))| (pdb_id, cid))
        .collect()
}

fn has_any_shared_pdb_stem(class_pdb_maps: &[BTreeMap<[u8; 4], P3dChainId>]) -> bool {
    let mut seen_once: BTreeSet<[u8; 4]> = BTreeSet::new();
    for map in class_pdb_maps {
        for &pdb_id in map.keys() {
            if !seen_once.insert(pdb_id) {
                return true;
            }
        }
    }
    false
}

/// Collects up to `MAX_P1D_FALLBACK_STEMS_PER_HIT` distinct experimental wwPDB stems from a
/// `.p3d.p1d` hit and its `INV-P1D-COALIGNED-DEDUP-3` `BySeqHash` identical-sequence siblings,
/// filtering out AFDB/ESM models before applying the distinct-stem cap.
fn collect_experimental_stems_for_p1d_hit(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    packed_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    hit_cid: P3dChainId,
) -> BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> {
    let mut hit_stems: BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> = BTreeMap::new();
    let mut consider_cid = |cid: P3dChainId| {
        let Some(sid) = SeqId::new(cid.get()) else {
            return;
        };
        let Ok(acc) = p3d.metadata().get_accession(sid) else {
            return;
        };
        let Some(pdb_id) = parse_experimental_pdb_id_4(&acc, cid.get()) else {
            return;
        };
        if hit_stems.len() >= MAX_P1D_FALLBACK_STEMS_PER_HIT && !hit_stems.contains_key(&pdb_id) {
            return;
        }
        upsert_class_pdb_rep(p3d, packed_table, &mut hit_stems, pdb_id, cid, 0);
    };

    consider_cid(hit_cid);
    if let Some(entry) = p3d.index_view().chain_entry(hit_cid)
        && let Some(seq_hash) = SeqHash64::from_raw(entry.seq_hash64)
    {
        for sib_cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
            if sib_cid != hit_cid {
                consider_cid(sib_cid);
            }
        }
    }
    hit_stems
}

fn augment_class_pdb_maps_with_p1d_fallback(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chains: &[ParsedFastaChain],
    classes: &[Vec<usize>],
    class_pdb_maps: &mut [BTreeMap<[u8; 4], P3dChainId>],
) {
    let p1d = p3d.companion_p1d();
    if p1d.index_view().syncmer_index().is_none() {
        return;
    }
    let packed_table = p3d.packed_residue_table();
    for (u, c_indices) in classes.iter().enumerate() {
        let rep_idx = c_indices[0];
        let mut hits: Vec<_> = p1d
            .search_homologous_clusters(&chains[rep_idx].residues, 40, None)
            .into_iter()
            .filter(|h| h.pct_id_to_query >= 40 && h.cov_query >= 40)
            .collect();
        if hits.is_empty() {
            continue;
        }
        hits.sort_unstable_by(|a, b| {
            b.pct_id_to_query
                .cmp(&a.pct_id_to_query)
                .then_with(|| b.cov_query.cmp(&a.cov_query))
                .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                .then_with(|| a.centroid_seq_id.cmp(&b.centroid_seq_id))
        });

        let mut ranked: BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> = BTreeMap::new();
        for (&pdb_id, &cid) in &class_pdb_maps[u] {
            upsert_class_pdb_rep(p3d, packed_table.as_ref(), &mut ranked, pdb_id, cid, 0);
        }
        let mut experimental_hits_used = 0usize;
        for hit in hits {
            if experimental_hits_used >= MAX_P1D_FALLBACK_HITS_PER_CLASS
                || ranked.len() >= MAX_P1D_FALLBACK_STEMS_PER_CLASS
            {
                break;
            }
            let Some(hit_cid) = P3dChainId::new(hit.centroid_seq_id.get()) else {
                continue;
            };
            let hit_stems =
                collect_experimental_stems_for_p1d_hit(p3d, packed_table.as_ref(), hit_cid);
            if hit_stems.is_empty() {
                // Skip AFDB/ESM-only hits without consuming the experimental-yielding hit cap.
                continue;
            }
            experimental_hits_used += 1;
            let hit_rank = u16::try_from(experimental_hits_used).unwrap_or(u16::MAX);
            for (pdb_id, (_, cid)) in hit_stems {
                if ranked.len() >= MAX_P1D_FALLBACK_STEMS_PER_CLASS && !ranked.contains_key(&pdb_id)
                {
                    break;
                }
                upsert_class_pdb_rep(
                    p3d,
                    packed_table.as_ref(),
                    &mut ranked,
                    pdb_id,
                    cid,
                    hit_rank,
                );
            }
        }
        class_pdb_maps[u] = ranked
            .into_iter()
            .map(|(pdb_id, (_, cid))| (pdb_id, cid))
            .collect();
    }
}

fn monomer_novelty_hit_rank_key(
    hit: &P3dStructuralSearchHitDto,
) -> (
    core::cmp::Reverse<bool>,
    core::cmp::Reverse<u8>,
    core::cmp::Reverse<u8>,
    core::cmp::Reverse<i32>,
    u32,
) {
    let solved_tier = hit.pct_id_1d >= 85 && hit.cov_query >= 80;
    (
        core::cmp::Reverse(solved_tier),
        core::cmp::Reverse(hit.pct_id_1d),
        core::cmp::Reverse(hit.cov_query),
        core::cmp::Reverse(tm_milli_i32(hit.tm_score)),
        hit.chain_id,
    )
}

/// Returns `true` iff `hit` is a valid, clean (experimental, non-unmodeled, non-low-complexity)
/// wwPDB chain meeting the monomer `AlreadySolved` identity and coverage bar
/// (`INV-W4C-TEMPLATE-CATALOG-3`, `INV-W1A-X-GUARD-3LAYER-2`, `INV-W4C-POLYALA-ENTROPY-4`).
pub(crate) fn is_solved_experimental_hit(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    packed_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    hit: &P3dStructuralSearchHitDto,
) -> bool {
    if !passes_monomer_pdb_novelty_floor(hit) || hit.pct_id_1d < 85 || hit.cov_query < 80 {
        return false;
    }
    if parse_experimental_pdb_id_4(hit_raw_accession_source(hit), hit.chain_id).is_none() {
        return false;
    }
    let Some(cid) = P3dChainId::new(hit.chain_id) else {
        return false;
    };
    p3d.index_view()
        .soa_3d()
        .source(cid.get() as usize)
        .is_some_and(StructureSource::is_experimental)
        && !is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table, cid)
}

fn union_monomer_catalog_hits(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cargo_chains: &[ParsedFastaChain],
    chain_idx: usize,
    catalog: &ResolvedTemplateCatalog,
    per_chain_hits: &ChainStructuralHitCsr,
) -> Option<ChainStructuralHitCsr> {
    let entry = catalog.entries.get(chain_idx).and_then(Option::as_ref)?;
    if entry.experimental_cids.is_empty() {
        return None;
    }
    let existing = per_chain_hits.hits_for_chain(chain_idx);
    let existing_ids: BTreeSet<u32> = existing.iter().map(|h| h.chain_id).collect();
    let packed_table = p3d.packed_residue_table();
    let existing_has_solved = existing
        .iter()
        .any(|h| is_solved_experimental_hit(p3d, packed_table.as_ref(), h));
    let primary_missing = entry
        .primary_exp_cid
        .filter(|prim| !existing_ids.contains(&prim.get()));

    // Fast path: when `per_chain_hits` already holds an `AlreadySolved` experimental PDB AND
    // `primary_exp_cid` is already present (or absent), avoid redundant SW evaluations.
    let mut evaluated: Vec<P3dStructuralSearchHitDto> = Vec::new();
    if let Some(prim) = primary_missing {
        let prim_hits: Vec<P3dStructuralSearchHitDto> = p3d
            .evaluate_direct_template_candidates_with_3di(
                &cargo_chains[chain_idx].residues,
                None,
                &[prim],
            )
            .into_iter()
            .filter(passes_template_hit_gate)
            .collect();
        evaluated.extend(prim_hits);
    }
    let has_solved_after_primary = existing_has_solved
        || evaluated
            .iter()
            .any(|h| is_solved_experimental_hit(p3d, packed_table.as_ref(), h));
    if !has_solved_after_primary && entry.primary_exp_cid.is_none() {
        let secondary_cids: Vec<P3dChainId> = entry
            .experimental_cids
            .iter()
            .copied()
            .filter(|cid| !existing_ids.contains(&cid.get()))
            .take(4)
            .collect();
        if !secondary_cids.is_empty() {
            evaluated.extend(
                p3d.evaluate_direct_template_candidates_with_3di(
                    &cargo_chains[chain_idx].residues,
                    None,
                    &secondary_cids,
                )
                .into_iter()
                .filter(passes_template_hit_gate),
            );
        }
    }

    let needs_primary_reorder = entry.primary_exp_cid.is_some_and(|prim| {
        existing.len() > 1
            && existing
                .first()
                .is_some_and(|first| first.chain_id != prim.get())
            && existing_ids.contains(&prim.get())
    });
    if evaluated.is_empty() && !needs_primary_reorder {
        return None;
    }
    let mut rebuilt = ChainStructuralHitCsr::with_chain_capacity(per_chain_hits.num_chains());
    for idx in 0..per_chain_hits.num_chains() {
        let mut merged = per_chain_hits.hits_for_chain(idx).to_vec();
        if idx == chain_idx {
            let mut seen: BTreeSet<u32> = merged.iter().map(|h| h.chain_id).collect();
            for hit in &evaluated {
                if seen.insert(hit.chain_id) {
                    merged.push(hit.clone());
                }
            }
            merged.sort_by_key(monomer_novelty_hit_rank_key);
        }
        rebuilt.push_chain_hits(merged);
    }
    Some(rebuilt)
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CatalogMultimerStemRank {
    inv_covered_classes: core::cmp::Reverse<usize>,
    inv_in_assembly1: core::cmp::Reverse<bool>,
    inv_span_len: core::cmp::Reverse<u16>,
    resolution_nulls_last: u16,
    pdb_id: [u8; 4],
}

fn stem_for_p3d_chain_id(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
) -> Option<[u8; 4]> {
    let sid = SeqId::new(cid.get())?;
    let acc = p3d
        .metadata()
        .get_accession(sid)
        .ok()
        .filter(|a| !a.is_empty())
        .or_else(|| p3d.secondary_accession(cid).map(str::to_owned))?;
    parse_experimental_pdb_id_4(&acc, cid.get())
}

/// Returns `true` iff `per_chain_hits` already contains a shared exact (`>= 95% id`, `>= 90% cov`)
/// clean (experimental, non-unmodeled, non-low-complexity) wwPDB stem covering every valid
/// `FullProtein` cargo equivalence class (`INV-W4C-TEMPLATE-CATALOG-3`,
/// `INV-W1A-X-GUARD-3LAYER-2`, `INV-W4C-POLYALA-ENTROPY-4`).
pub(crate) fn multimer_hits_already_have_exact_shared_stem(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cargo_chains: &[ParsedFastaChain],
    chain_modes: &[super::chain_eval::ChainAuditExecutionMode],
    per_chain_hits: &ChainStructuralHitCsr,
) -> bool {
    let valid_indices: Vec<usize> = (0..cargo_chains.len())
        .filter(|&idx| {
            chain_modes
                .get(idx)
                .copied()
                .unwrap_or(super::chain_eval::ChainAuditExecutionMode::FullProtein)
                == super::chain_eval::ChainAuditExecutionMode::FullProtein
                && !is_low_complexity_sequence(&cargo_chains[idx].residues)
        })
        .collect();
    if valid_indices.len() < 2 {
        return false;
    }
    let valid_chains: Vec<ParsedFastaChain> = valid_indices
        .iter()
        .map(|&idx| cargo_chains[idx].clone())
        .collect();
    let (sub_classes, _) = build_query_equivalence_classes(&valid_chains, valid_chains.len());
    let classes: Vec<Vec<usize>> = sub_classes
        .into_iter()
        .map(|cls| {
            cls.chain_indices
                .into_iter()
                .map(|sub_i| valid_indices[sub_i])
                .collect()
        })
        .collect();
    has_already_solved_exact_shared_stem_in_hits(p3d, &classes, per_chain_hits)
}

fn has_already_solved_exact_shared_stem_in_hits(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[Vec<usize>],
    per_chain_hits: &ChainStructuralHitCsr,
) -> bool {
    // Pure homomers (`classes.len() < 2`) must never short-circuit on a single-chain monomeric hit
    // so `ResolvedTemplateCatalog` can still surface solved homooligomers (`INV-W4C-TEMPLATE-CATALOG-3`).
    if classes.len() < 2 {
        return false;
    }
    let soa = p3d.index_view().soa_3d();
    let packed_table = p3d.packed_residue_table();
    let mut shared: Option<BTreeSet<[u8; 4]>> = None;
    let mut stem_distinct_cids: BTreeMap<[u8; 4], BTreeSet<u32>> = BTreeMap::new();
    for c_indices in classes {
        let mut cls_solved: BTreeSet<[u8; 4]> = BTreeSet::new();
        for hit in per_chain_hits.hits_for_chain(c_indices[0]) {
            if hit.pct_id_1d >= 95
                && hit.cov_query >= 90
                && let Some(pdb_id) =
                    parse_experimental_pdb_id_4(hit_raw_accession_source(hit), hit.chain_id)
                && let Some(cid) = P3dChainId::new(hit.chain_id)
                && soa
                    .source(cid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
                && !is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cid)
            {
                cls_solved.insert(pdb_id);
                stem_distinct_cids
                    .entry(pdb_id)
                    .or_default()
                    .insert(hit.chain_id);
            }
        }
        shared = Some(match shared {
            None => cls_solved,
            Some(prev) => prev.intersection(&cls_solved).copied().collect(),
        });
        if shared.as_ref().is_none_or(BTreeSet::is_empty) {
            return false;
        }
    }
    shared.is_some_and(|stems| {
        stems.iter().any(|pdb_id| {
            stem_distinct_cids
                .get(pdb_id)
                .is_some_and(|cids| cids.len() >= classes.len())
        })
    })
}

fn select_permutation_invariant_catalog_stems(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[Vec<usize>],
    catalog: &ResolvedTemplateCatalog,
) -> Vec<[u8; 4]> {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let chains = view.chains();
    let mut primary_stems: BTreeSet<[u8; 4]> = BTreeSet::new();
    let mut stem_classes: BTreeMap<[u8; 4], (BTreeSet<usize>, bool, u16, u16)> = BTreeMap::new();

    for (u, c_indices) in classes.iter().enumerate() {
        for &c_idx in c_indices {
            let Some(entry) = catalog.entries.get(c_idx).and_then(Option::as_ref) else {
                continue;
            };
            if let Some(prim) = entry.primary_exp_cid
                && let Some(pdb_id) = stem_for_p3d_chain_id(p3d, prim)
            {
                primary_stems.insert(pdb_id);
            }
            for &cid in &entry.experimental_cids {
                let Some(pdb_id) = stem_for_p3d_chain_id(p3d, cid) else {
                    continue;
                };
                let idx = cid.get() as usize;
                let in_asm1 = soa
                    .chain_assembly_meta(idx)
                    .is_some_and(RawChainAssemblyMeta::in_assembly1);
                let span_len = chains.get(idx).map_or(0, |c| c.span_len);
                let res_nulls_last = soa.resolution(idx).map_or(
                    u16::MAX,
                    pvault_core::types::ExperimentalResolution::hundredths,
                );
                let slot = stem_classes
                    .entry(pdb_id)
                    .or_insert_with(|| (BTreeSet::new(), false, 0, u16::MAX));
                slot.0.insert(u);
                slot.1 |= in_asm1;
                slot.2 = slot.2.max(span_len);
                slot.3 = slot.3.min(res_nulls_last);
            }
        }
    }

    let mut admitted: Vec<[u8; 4]> = primary_stems.iter().copied().collect();
    let cap = MAX_CATALOG_STEMS_FOR_NOVELTY.max(admitted.len());
    let mut secondary: Vec<CatalogMultimerStemRank> = stem_classes
        .into_iter()
        .filter(|(pdb_id, _)| !primary_stems.contains(pdb_id))
        .map(
            |(pdb_id, (cls_set, in_asm1, span_len, res_nulls_last))| CatalogMultimerStemRank {
                inv_covered_classes: core::cmp::Reverse(cls_set.len()),
                inv_in_assembly1: core::cmp::Reverse(in_asm1),
                inv_span_len: core::cmp::Reverse(span_len),
                resolution_nulls_last: res_nulls_last,
                pdb_id,
            },
        )
        .collect();
    secondary.sort_unstable();
    for cand in secondary {
        if admitted.len() >= cap {
            break;
        }
        admitted.push(cand.pdb_id);
    }
    admitted
}

fn build_multimer_catalog_proposals(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[Vec<usize>],
    catalog: &ResolvedTemplateCatalog,
    per_chain_hits: &ChainStructuralHitCsr,
    admitted_stems: &[[u8; 4]],
) -> Vec<Vec<P3dChainId>> {
    let existing_per_class: Vec<BTreeSet<u32>> = classes
        .iter()
        .map(|c_indices| {
            per_chain_hits
                .hits_for_chain(c_indices[0])
                .iter()
                .map(|h| h.chain_id)
                .collect()
        })
        .collect();
    let mut proposals: Vec<Vec<P3dChainId>> = vec![Vec::new(); classes.len()];
    for (u, c_indices) in classes.iter().enumerate() {
        for &c_idx in c_indices {
            if let Some(entry) = catalog.entries.get(c_idx).and_then(Option::as_ref) {
                for &cid in &entry.experimental_cids {
                    push_unique_bounded_cid(&mut proposals[u], &existing_per_class[u], cid);
                }
            }
        }
    }
    for &pdb_id in admitted_stems {
        let stem_cids = collect_unique_entity_stem_cids(p3d, pdb_id);
        for (u, prop) in proposals.iter_mut().enumerate() {
            for &sib_cid in &stem_cids {
                push_unique_bounded_cid(prop, &existing_per_class[u], sib_cid);
            }
        }
    }
    proposals
}

fn union_multimer_catalog_hits(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cargo_chains: &[ParsedFastaChain],
    valid_indices: &[usize],
    catalog: &ResolvedTemplateCatalog,
    per_chain_hits: &ChainStructuralHitCsr,
) -> Option<ChainStructuralHitCsr> {
    let valid_chains: Vec<ParsedFastaChain> = valid_indices
        .iter()
        .map(|&idx| cargo_chains[idx].clone())
        .collect();
    let (sub_classes, _) = build_query_equivalence_classes(&valid_chains, valid_chains.len());
    let classes: Vec<Vec<usize>> = sub_classes
        .into_iter()
        .map(|cls| {
            cls.chain_indices
                .into_iter()
                .map(|sub_i| valid_indices[sub_i])
                .collect()
        })
        .collect();
    if classes.is_empty()
        || has_already_solved_exact_shared_stem_in_hits(p3d, &classes, per_chain_hits)
    {
        return None;
    }

    let admitted_stems = select_permutation_invariant_catalog_stems(p3d, &classes, catalog);
    if admitted_stems.is_empty() {
        return None;
    }
    let proposals =
        build_multimer_catalog_proposals(p3d, &classes, catalog, per_chain_hits, &admitted_stems);
    if proposals.iter().all(Vec::is_empty) {
        return None;
    }

    let mut extra_hits_per_class: Vec<Vec<P3dStructuralSearchHitDto>> =
        Vec::with_capacity(classes.len());
    let mut any_added = false;
    for (u, cids) in proposals.iter().enumerate() {
        if cids.is_empty() {
            extra_hits_per_class.push(Vec::new());
            continue;
        }
        let rep_idx = classes[u][0];
        let evaluated: Vec<P3dStructuralSearchHitDto> = p3d
            .evaluate_direct_template_candidates_with_3di(
                &cargo_chains[rep_idx].residues,
                None,
                cids,
            )
            .into_iter()
            .filter(passes_template_hit_gate)
            .collect();
        if !evaluated.is_empty() {
            any_added = true;
        }
        extra_hits_per_class.push(evaluated);
    }
    if !any_added {
        return None;
    }
    let mut merged = per_chain_hits.clone();
    merge_extra_class_hits_into_csr(
        cargo_chains.len(),
        &classes,
        &extra_hits_per_class,
        &mut merged,
    );
    pvault_query::service::colabfold::boost_shared_quaternary_template_hits(&mut merged);
    Some(merged)
}

fn push_unique_bounded_cid(
    target: &mut Vec<P3dChainId>,
    existing: &BTreeSet<u32>,
    cid: P3dChainId,
) {
    if target.len() >= MAX_AUGMENT_EVAL_CIDS_PER_CLASS
        || existing.contains(&cid.get())
        || target.contains(&cid)
    {
        return;
    }
    target.push(cid);
}

fn collect_unique_entity_stem_cids(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: [u8; 4],
) -> Vec<P3dChainId> {
    let Ok(pdb_str) = core::str::from_utf8(&pdb_id) else {
        return Vec::new();
    };
    let view = p3d.index_view();
    let packed_table = p3d.packed_residue_table();
    let mut seen_entities: BTreeSet<(u64, u16)> = BTreeSet::new();
    let mut out = Vec::new();
    for (_, sib_cid, _) in enumerate_stem_prefix_chains(p3d, pdb_str) {
        if let Some(entry) = view.chain_entry(sib_cid) {
            let key = (entry.seq_hash64, entry.span_len);
            if seen_entities.insert(key)
                && !is_unmodeled_or_low_complexity_p3d_chain_with_table(
                    packed_table.as_ref(),
                    sib_cid,
                )
            {
                out.push(sib_cid);
            }
        }
    }
    out
}

struct HeteromerPdbRankCandidate {
    inv_covered_classes: core::cmp::Reverse<usize>,
    inv_stoich_fit: core::cmp::Reverse<u32>,
    best_res_nulls_last: u16,
    pdb_id: [u8; 4],
    covered: Vec<(usize, P3dChainId)>,
}

impl HeteromerPdbRankCandidate {
    #[inline]
    const fn sort_key(
        &self,
    ) -> (
        core::cmp::Reverse<usize>,
        core::cmp::Reverse<u32>,
        u16,
        [u8; 4],
    ) {
        (
            self.inv_covered_classes,
            self.inv_stoich_fit,
            self.best_res_nulls_last,
            self.pdb_id,
        )
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct HomomerPdbRankCandidate {
    inv_meets_stoich: core::cmp::Reverse<bool>,
    inv_matched_copies: core::cmp::Reverse<u16>,
    inv_in_assembly1: core::cmp::Reverse<bool>,
    inv_span_len: core::cmp::Reverse<u16>,
    res_nulls_last: u16,
    pdb_id: [u8; 4],
    cid: P3dChainId,
}

fn merge_extra_class_hits_into_csr(
    num_chains: usize,
    classes: &[Vec<usize>],
    extra_hits_per_class: &[Vec<P3dStructuralSearchHitDto>],
    per_chain_hits: &mut ChainStructuralHitCsr,
) {
    let mut chain_to_class = vec![None; num_chains];
    for (u, c_indices) in classes.iter().enumerate() {
        for &c_idx in c_indices {
            chain_to_class[c_idx] = Some(u);
        }
    }
    let mut rebuilt = ChainStructuralHitCsr::with_chain_capacity(num_chains);
    for (c_idx, cls_opt) in chain_to_class.iter().enumerate() {
        let mut merged = per_chain_hits.hits_for_chain(c_idx).to_vec();
        if let Some(u) = *cls_opt
            && !extra_hits_per_class[u].is_empty()
        {
            let mut seen: BTreeSet<u32> = merged.iter().map(|h| h.chain_id).collect();
            for hit in &extra_hits_per_class[u] {
                if seen.insert(hit.chain_id) {
                    merged.push(hit.clone());
                }
            }
        }
        rebuilt.push_chain_hits(merged);
    }
    *per_chain_hits = rebuilt;
}

fn select_heteromer_augment_cids(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[Vec<usize>],
    class_pdb_maps: &[BTreeMap<[u8; 4], P3dChainId>],
    existing_cids: &[BTreeSet<u32>],
) -> Vec<Vec<P3dChainId>> {
    let mut pdb_coverage: BTreeMap<[u8; 4], Vec<(usize, P3dChainId)>> = BTreeMap::new();
    for (u, pdb_map) in class_pdb_maps.iter().enumerate() {
        for (&pdb_id, &cid) in pdb_map {
            pdb_coverage.entry(pdb_id).or_default().push((u, cid));
        }
    }
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let mut ranked: Vec<HeteromerPdbRankCandidate> = pdb_coverage
        .into_iter()
        .filter(|(_, cov)| cov.len() >= 2)
        .map(|(pdb_id, cov)| {
            let mut stoich_fit = 0u32;
            let mut best_res = u16::MAX;
            for &(u, cid) in &cov {
                let c_idx = cid.get() as usize;
                let req = u16::try_from(classes[u].len()).unwrap_or(u16::MAX);
                let fit = soa.chain_assembly_meta(c_idx).map_or(1u16, |m| {
                    let copies = m.assembly1_homomer_copies.max(u16::from(m.in_assembly1()));
                    copies.min(req)
                });
                stoich_fit = stoich_fit.saturating_add(u32::from(fit));
                let res = soa.resolution(c_idx).map_or(
                    u16::MAX,
                    pvault_core::types::ExperimentalResolution::hundredths,
                );
                best_res = best_res.min(res);
            }
            HeteromerPdbRankCandidate {
                inv_covered_classes: core::cmp::Reverse(cov.len()),
                inv_stoich_fit: core::cmp::Reverse(stoich_fit),
                best_res_nulls_last: best_res,
                pdb_id,
                covered: cov,
            }
        })
        .collect();
    ranked.sort_unstable_by_key(HeteromerPdbRankCandidate::sort_key);

    let mut proposals: Vec<Vec<P3dChainId>> = vec![Vec::new(); classes.len()];
    for (rank_pos, cand) in ranked
        .into_iter()
        .take(MAX_CLUSTER_INTERSECTED_PDBS)
        .enumerate()
    {
        let mut distinct_reps = BTreeSet::new();
        let mut has_dup_rep = false;
        for &(u, cid) in &cand.covered {
            if !distinct_reps.insert(cid) {
                has_dup_rep = true;
            }
            push_unique_bounded_cid(&mut proposals[u], &existing_cids[u], cid);
        }
        let needs_entity_expansion = has_dup_rep
            || cand.covered.len() < classes.len()
            || rank_pos < MAX_STEM_ENTITY_EXPANSION_TOP_PDBS;
        if needs_entity_expansion {
            let stem_cids = collect_unique_entity_stem_cids(p3d, cand.pdb_id);
            for (u, prop) in proposals.iter_mut().enumerate() {
                for &sib_cid in &stem_cids {
                    push_unique_bounded_cid(prop, &existing_cids[u], sib_cid);
                }
            }
        }
    }
    proposals
}

fn select_homomer_augment_cids(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    required_copies: u16,
    class0_pdbs: &BTreeMap<[u8; 4], P3dChainId>,
    existing_cids: &BTreeSet<u32>,
) -> Vec<P3dChainId> {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let chains = view.chains();
    let mut ranked: Vec<HomomerPdbRankCandidate> = Vec::new();
    for (&pdb_id, &cid) in class0_pdbs {
        let c_idx = cid.get() as usize;
        let Some(meta) = soa.chain_assembly_meta(c_idx) else {
            continue;
        };
        if !meta.has_assembly1_meta() || meta.assembly1_homomer_copies < 2 {
            continue;
        }
        let copies = meta.assembly1_homomer_copies;
        let span_len = chains.get(c_idx).map_or(0, |c| c.span_len);
        let res_nulls_last = soa.resolution(c_idx).map_or(
            u16::MAX,
            pvault_core::types::ExperimentalResolution::hundredths,
        );
        ranked.push(HomomerPdbRankCandidate {
            inv_meets_stoich: core::cmp::Reverse(copies >= required_copies),
            inv_matched_copies: core::cmp::Reverse(copies.min(required_copies)),
            inv_in_assembly1: core::cmp::Reverse(meta.in_assembly1()),
            inv_span_len: core::cmp::Reverse(span_len),
            res_nulls_last,
            pdb_id,
            cid,
        });
    }
    ranked.sort_unstable();
    let mut out = Vec::with_capacity(MAX_HOMOMER_AUGMENT_PDBS);
    for cand in ranked {
        if out.len() >= MAX_HOMOMER_AUGMENT_PDBS {
            break;
        }
        if !existing_cids.contains(&cand.cid.get()) && !out.contains(&cand.cid) {
            out.push(cand.cid);
        }
    }
    out
}

fn enumerate_stem_prefix_chains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
) -> Vec<(String, P3dChainId, String)> {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let src_filter = p3d.default_template_source_filter();
    let Some(limit) = NonZeroU32::new(MAX_STEM_PREFIX_CHAINS) else {
        return Vec::new();
    };
    let mut raw_sids: Vec<SeqId> = Vec::new();
    let upper_prefix = format!("{pdb_id}_");
    p3d.metadata()
        .for_each_accession_prefix_seq_id(&upper_prefix, limit, |sid| raw_sids.push(sid));
    if raw_sids.is_empty() {
        let lower_prefix = format!("{}_", pdb_id.to_ascii_lowercase());
        if lower_prefix != upper_prefix {
            p3d.metadata()
                .for_each_accession_prefix_seq_id(&lower_prefix, limit, |sid| raw_sids.push(sid));
        }
    }
    let mut out = Vec::with_capacity(raw_sids.len());
    for sid in raw_sids {
        let Some(sib_cid) = P3dChainId::new(sid.get()) else {
            continue;
        };
        let sib_idx = sib_cid.get() as usize;
        if !src_filter.accepts(soa.source(sib_idx))
            || view.chain_entry(sib_cid).is_none_or(|se| se.span_len == 0)
        {
            continue;
        }
        let primary_acc = p3d
            .metadata()
            .get_accession(sid)
            .ok()
            .filter(|a| !a.is_empty());
        let Some(sib_acc) =
            primary_acc.or_else(|| p3d.secondary_accession(sib_cid).map(str::to_owned))
        else {
            continue;
        };
        let (sib_stem, sib_chain) = split_colabfold_template_and_chain(&sib_acc, sib_cid.get());
        if sib_stem.len() == 4 && sib_stem.eq_ignore_ascii_case(pdb_id) {
            out.push((sib_chain, sib_cid, sib_acc));
        }
    }
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

fn select_top_homomer_expansion_stems(
    by_stem: &BTreeMap<String, BTreeMap<PolymerEntityKey, StemPolymerEntity>>,
) -> BTreeSet<String> {
    let mut ranked: Vec<(usize, u8, u8, i32, &str)> = Vec::with_capacity(by_stem.len());
    for (pdb_id, entities) in by_stem {
        let mut matched_classes: BTreeSet<usize> = BTreeSet::new();
        let mut max_id = 0u8;
        let mut max_cov = 0u8;
        let mut max_tm = 0i32;
        for ent in entities.values() {
            for (&u, edge) in &ent.class_best {
                matched_classes.insert(u);
                max_id = max_id.max(edge.pct_id_1d);
                max_cov = max_cov.max(edge.cov_query);
                max_tm = max_tm.max(tm_milli_i32(edge.tm_score));
            }
        }
        ranked.push((matched_classes.len(), max_id, max_cov, max_tm, pdb_id));
    }
    ranked.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.4.cmp(b.4))
    });
    ranked
        .into_iter()
        .take(MAX_HOMOMER_EXPANSION_STEMS)
        .map(|(_, _, _, _, pdb_id)| pdb_id.to_owned())
        .collect()
}

#[inline]
fn is_exact_identity_se3(op: &RawAssemblyOp) -> bool {
    const IDENTITY_ROT: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    op.rot_3x3
        .iter()
        .zip(IDENTITY_ROT)
        .all(|(&a, b)| (a - b).abs() <= f32::EPSILON)
        && op.trans.iter().all(|&v| v.abs() <= f32::EPSILON)
}

#[derive(Copy, Clone)]
struct AdmittedAssemblyOp {
    op_idx: usize,
    source_cid: P3dChainId,
    op: RawAssemblyOp,
}

fn allocate_unique_mate_label(
    base_chain: &str,
    raw_label: &str,
    existing: &BTreeMap<String, StemChainRecord>,
    next_suffix: &mut u32,
) -> String {
    if !raw_label.is_empty() && !existing.contains_key(raw_label) {
        return raw_label.to_owned();
    }
    loop {
        let cand = format!("{base_chain}#{}", *next_suffix);
        *next_suffix = next_suffix.saturating_add(1);
        if !existing.contains_key(&cand) {
            return cand;
        }
    }
}

fn insert_admitted_op_into_rebuilt(
    pdb_id: &str,
    fallback_base_chain: &str,
    admitted: AdmittedAssemblyOp,
    rebuilt: &mut BTreeMap<String, StemChainRecord>,
    next_suffix: &mut u32,
) {
    let mate_label = allocate_unique_mate_label(
        fallback_base_chain,
        admitted.op.mate_chain_label_str(),
        rebuilt,
        next_suffix,
    );
    let proximity_rank = u16::try_from(admitted.op_idx).unwrap_or(u16::MAX);
    let resolved = if is_exact_identity_se3(&admitted.op) {
        ResolvedAssemblyChain::stored(admitted.source_cid)
    } else {
        ResolvedAssemblyChain::virtual_mate(admitted.source_cid, admitted.op)
    };
    rebuilt.insert(
        mate_label.clone(),
        StemChainRecord {
            resolved: Some(resolved),
            accession: format!("{pdb_id}_{mate_label}"),
            proximity_rank,
        },
    );
}

fn collect_entity_stored_seeds(
    ent: &StemPolymerEntity,
) -> Vec<(String, P3dChainId, StemChainRecord)> {
    ent.pdb_chains
        .iter()
        .filter_map(|(ch, rec)| {
            rec.resolved
                .filter(|rc| rc.se3_op.is_none())
                .map(|rc| (ch.clone(), rc.source_cid, rec.clone()))
        })
        .collect()
}

#[inline]
const fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// Bitwise $SE(3)$ operator identity key (`-0.0` canonicalized to `+0.0`) preventing both
/// 4-byte `mate_chain_label` truncation collisions (`AAA#2`/`AAA#3`) and duplicate-op ghost
/// chains prior to materialization (`INV-W2B-BIOMT-STOICH-RANK-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalSe3OpKey {
    source_chain_id: u32,
    rot_bits: [u32; 9],
    trans_bits: [u32; 3],
}

impl CanonicalSe3OpKey {
    #[inline]
    const fn from_op(op: &RawAssemblyOp) -> Self {
        Self {
            source_chain_id: op.source_chain_id,
            rot_bits: [
                canonical_f32_bits(op.rot_3x3[0]),
                canonical_f32_bits(op.rot_3x3[1]),
                canonical_f32_bits(op.rot_3x3[2]),
                canonical_f32_bits(op.rot_3x3[3]),
                canonical_f32_bits(op.rot_3x3[4]),
                canonical_f32_bits(op.rot_3x3[5]),
                canonical_f32_bits(op.rot_3x3[6]),
                canonical_f32_bits(op.rot_3x3[7]),
                canonical_f32_bits(op.rot_3x3[8]),
            ],
            trans_bits: [
                canonical_f32_bits(op.trans[0]),
                canonical_f32_bits(op.trans[1]),
                canonical_f32_bits(op.trans[2]),
            ],
        }
    }
}

#[inline]
fn is_valid_biomt_assembly1_op(op: &RawAssemblyOp) -> bool {
    (op.flags & ASM_OP_BIOMT_ASSEMBLY1) != 0 && op.is_valid_proper_se3()
}

fn stem_has_valid_biomt_assembly1_ops(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    merged: &[StemPolymerEntity],
) -> bool {
    merged.iter().any(|ent| {
        ent.pdb_chains.values().any(|rec| {
            rec.resolved.is_some_and(|rc| {
                rc.se3_op.is_none()
                    && p3d.assembly_entry_id(rc.source_cid).is_some_and(|eid| {
                        p3d.assembly_ops_for_entry(eid)
                            .iter()
                            .take(MAX_ASSEMBLY1_OPS_PER_ENTRY)
                            .any(is_valid_biomt_assembly1_op)
                    })
            })
        })
    })
}

fn bucket_entry_assembly1_ops_by_entity(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    entry_id: u32,
    all_seeds: &[Vec<(String, P3dChainId, StemChainRecord)>],
    entity_cids: &[BTreeSet<P3dChainId>],
    match_ctx: &mut SiblingMatchContext,
) -> Vec<Vec<AdmittedAssemblyOp>> {
    let ops = p3d.assembly_ops_for_entry(entry_id);
    let capped_len = ops.len().min(MAX_ASSEMBLY1_OPS_PER_ENTRY);
    let mut buckets: Vec<Vec<AdmittedAssemblyOp>> = vec![Vec::new(); all_seeds.len()];
    let mut seen_keys: Vec<(usize, CanonicalSe3OpKey)> = Vec::with_capacity(capped_len);
    for (op_idx, op) in ops.iter().take(MAX_ASSEMBLY1_OPS_PER_ENTRY).enumerate() {
        if !is_valid_biomt_assembly1_op(op) {
            continue;
        }
        let Some(op_src_cid) = P3dChainId::new(op.source_chain_id) else {
            continue;
        };
        let matched_ent = entity_cids
            .iter()
            .position(|cids| cids.contains(&op_src_cid))
            .or_else(|| {
                all_seeds.iter().position(|seeds| {
                    seeds.first().is_some_and(|&(_, seed_cid, _)| {
                        chains_belong_to_same_polymer_entity(p3d, seed_cid, op_src_cid, match_ctx)
                    })
                })
            });
        if let Some(target_ent) = matched_ent {
            let dedup_key = (target_ent, CanonicalSe3OpKey::from_op(op));
            if seen_keys.contains(&dedup_key) {
                continue;
            }
            seen_keys.push(dedup_key);
            buckets[target_ent].push(AdmittedAssemblyOp {
                op_idx,
                source_cid: op_src_cid,
                op: *op,
            });
        }
    }
    buckets
}

fn rebuild_stem_entities_in_single_assembly1_frame(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    merged: &mut [StemPolymerEntity],
    match_ctx: &mut SiblingMatchContext,
) {
    let all_seeds: Vec<Vec<(String, P3dChainId, StemChainRecord)>> =
        merged.iter().map(collect_entity_stored_seeds).collect();
    let entity_cids: Vec<BTreeSet<P3dChainId>> = all_seeds
        .iter()
        .map(|seeds| seeds.iter().map(|&(_, cid, _)| cid).collect())
        .collect();

    // Resolve the single shared `PV3DASM2` entry carrying valid `ASM_OP_BIOMT_ASSEMBLY1` ops so
    // all matched polymer entities share one canonical Assembly 1 world frame (`INV-ASM-ENTRY-4`).
    let shared_entry_id = all_seeds.iter().find_map(|seeds| {
        seeds.iter().find_map(|(_, cid, _)| {
            let eid = p3d.assembly_entry_id(*cid)?;
            p3d.assembly_ops_for_entry(eid)
                .iter()
                .take(MAX_ASSEMBLY1_OPS_PER_ENTRY)
                .any(is_valid_biomt_assembly1_op)
                .then_some(eid)
        })
    });

    let Some(entry_id) = shared_entry_id else {
        return;
    };

    let buckets =
        bucket_entry_assembly1_ops_by_entity(p3d, entry_id, &all_seeds, &entity_cids, match_ctx);

    for (ent_idx, (ent, seeds)) in merged.iter_mut().zip(&all_seeds).enumerate() {
        if seeds.is_empty() || buckets[ent_idx].is_empty() {
            // Retain stored `in_assembly1` seeds when an entity was truncated beyond 128 ops.
            continue;
        }
        let fallback_base = seeds[0].0.as_str();
        let mut rebuilt: BTreeMap<String, StemChainRecord> = BTreeMap::new();
        let mut next_suffix = 2u32;
        for admitted in &buckets[ent_idx] {
            insert_admitted_op_into_rebuilt(
                pdb_id,
                fallback_base,
                *admitted,
                &mut rebuilt,
                &mut next_suffix,
            );
        }
        ent.pdb_chains = rebuilt;
    }
}

fn expand_entity_legacy_asu_ops(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pdb_id: &str,
    ent: &mut StemPolymerEntity,
) {
    let stored_seeds = collect_entity_stored_seeds(ent);
    // Legacy / unannotated `.pdb` path: each stored chain owns only its own Kabsch-deduplicated ASU mates.
    for (base_chain, base_cid, _) in stored_seeds {
        let ops = p3d.assembly_ops_for_chain(base_cid);
        let mut next_suffix = 2u32;
        for (op_idx, op) in ops.iter().enumerate() {
            if (op.flags & ASM_OP_ASU_IDENTICAL) == 0 || !op.is_valid_proper_se3() {
                continue;
            }
            let op_src_cid = P3dChainId::new(op.source_chain_id).unwrap_or(base_cid);
            if op_src_cid != base_cid || is_exact_identity_se3(op) {
                continue;
            }
            let mate_label = allocate_unique_mate_label(
                &base_chain,
                op.mate_chain_label_str(),
                &ent.pdb_chains,
                &mut next_suffix,
            );
            let proximity_rank = u16::try_from(op_idx.saturating_add(1)).unwrap_or(u16::MAX);
            ent.pdb_chains.insert(
                mate_label.clone(),
                StemChainRecord {
                    resolved: Some(ResolvedAssemblyChain::virtual_mate(op_src_cid, *op)),
                    accession: format!("{pdb_id}_{mate_label}"),
                    proximity_rank,
                },
            );
        }
    }
}

fn canonicalize_and_optionally_expand_stem_entities(
    pdb_id: &str,
    stem_entities: BTreeMap<PolymerEntityKey, StemPolymerEntity>,
    expand_siblings: bool,
    has_homomer_class: bool,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    match_ctx: &mut SiblingMatchContext,
) -> Vec<StemPolymerEntity> {
    let mut sorted: Vec<StemPolymerEntity> = stem_entities.into_values().collect();
    sorted.sort_by_key(StemPolymerEntity::canonical_seed);
    let Some(p3d) = p3d_opt else {
        return sorted;
    };

    let any_hit_excluded_from_assembly1 = sorted.iter().any(|ent| {
        ent.pdb_chains.values().any(|rec| {
            rec.resolved.is_some_and(|rc| {
                rc.se3_op.is_none()
                    && p3d
                        .chain_assembly_meta(rc.source_cid)
                        .is_some_and(|m| m.has_assembly1_meta() && !m.in_assembly1())
            })
        })
    });

    if expand_siblings || any_hit_excluded_from_assembly1 {
        let candidates = enumerate_stem_prefix_chains(p3d, pdb_id);
        for ent in &mut sorted {
            let Some(seed_cid) = ent.canonical_seed().1 else {
                continue;
            };
            for (sib_chain, sib_cid, sib_acc) in &candidates {
                if ent.pdb_chains.contains_key(sib_chain) {
                    continue;
                }
                if chains_belong_to_same_polymer_entity(p3d, seed_cid, *sib_cid, match_ctx) {
                    ent.pdb_chains.insert(
                        sib_chain.clone(),
                        StemChainRecord {
                            resolved: Some(ResolvedAssemblyChain::stored(*sib_cid)),
                            accession: sib_acc.clone(),
                            proximity_rank: 0,
                        },
                    );
                }
            }
        }
        sorted.sort_by_key(StemPolymerEntity::canonical_seed);
    }

    let mut merged: Vec<StemPolymerEntity> = if sorted.len() < 2 {
        sorted
    } else {
        let mut acc: Vec<StemPolymerEntity> = Vec::with_capacity(sorted.len());
        for ent in sorted {
            let ent_seed = ent.canonical_seed().1;
            let target_idx = ent_seed.and_then(|cid_b| {
                acc.iter().position(|prev| {
                    prev.canonical_seed().1.is_some_and(|cid_a| {
                        chains_belong_to_same_polymer_entity(p3d, cid_a, cid_b, match_ctx)
                    })
                })
            });
            if let Some(idx) = target_idx {
                acc[idx].merge_from(ent);
            } else {
                acc.push(ent);
            }
        }
        acc
    };

    let stem_has_assembly1_meta = merged.iter().any(|ent| {
        ent.pdb_chains.values().any(|rec| {
            rec.resolved.is_some_and(|rc| {
                rc.se3_op.is_none()
                    && p3d
                        .chain_assembly_meta(rc.source_cid)
                        .is_some_and(RawChainAssemblyMeta::has_assembly1_meta)
            })
        })
    });

    if stem_has_assembly1_meta {
        for ent in &mut merged {
            ent.pdb_chains.retain(|_, rec| {
                let Some(rc) = rec.resolved else {
                    return true;
                };
                if rc.se3_op.is_some() {
                    return true;
                }
                p3d.chain_assembly_meta(rc.source_cid)
                    .is_none_or(|m| !m.has_assembly1_meta() || m.in_assembly1())
            });
        }
        merged.retain(|ent| !ent.pdb_chains.is_empty());
    }

    let should_expand_ops = has_homomer_class
        || merged.len() >= 2
        || merged.first().is_some_and(|e| e.class_best.len() >= 2);
    if should_expand_ops {
        if stem_has_assembly1_meta || stem_has_valid_biomt_assembly1_ops(p3d, &merged) {
            rebuild_stem_entities_in_single_assembly1_frame(p3d, pdb_id, &mut merged, match_ctx);
        } else {
            for ent in &mut merged {
                expand_entity_legacy_asu_ops(p3d, pdb_id, ent);
            }
        }
    }

    merged
}

fn upsert_best_hit(slot: &mut Option<HitAlignmentSummary>, cand: HitAlignmentSummary) {
    if slot
        .as_ref()
        .is_none_or(|prev| cand.rank_key() > prev.rank_key())
    {
        *slot = Some(cand);
    }
}

fn ingest_hits_by_stem(
    parsed_chains: &[ParsedFastaChain],
    per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
    chain_to_class: &[usize],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) -> BTreeMap<String, BTreeMap<PolymerEntityKey, StemPolymerEntity>> {
    let mut by_stem: BTreeMap<String, BTreeMap<PolymerEntityKey, StemPolymerEntity>> =
        BTreeMap::new();
    for chain_idx in 0..per_chain_hits.num_chains() {
        if parsed_chains
            .get(chain_idx)
            .is_some_and(|c| is_low_complexity_sequence(&c.residues))
        {
            continue;
        }
        let u = chain_to_class.get(chain_idx).copied().unwrap_or(0);
        for hit in per_chain_hits.hits_for_chain(chain_idx) {
            if let Some(p3d) = p3d_opt
                && let Some(cid) = P3dChainId::new(hit.chain_id)
                && is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid)
            {
                continue;
            }
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let pdb_id = stem.to_ascii_uppercase();
            let stem_entities = by_stem.entry(pdb_id).or_default();
            let key = resolve_hit_entity_key(hit, &pdb_chain, p3d_opt, stem_entities);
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
    by_stem
}

fn filter_homomer_crystal_packing_chains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
    atoms_cache: &mut BTreeMap<P3dChainId, Option<Vec<BackboneResidueAtoms>>>,
) -> Option<BTreeMap<usize, BTreeSet<String>>> {
    let total_mappable: usize = assignment
        .iter()
        .filter_map(|&(u, e)| {
            Some(
                classes
                    .get(u)?
                    .chain_indices
                    .len()
                    .min(entities.get(e)?.pdb_chains.len()),
            )
        })
        .sum();
    if total_mappable < 2 {
        return None;
    }
    let needs_guard = assignment.iter().any(|&(u, e)| {
        let ent = entities.get(e);
        let is_homomer_slot = classes.get(u).is_some_and(|c| c.chain_indices.len() >= 2)
            && ent.is_some_and(|ent| ent.pdb_chains.len() >= 2);
        let has_virtual_se3_mate = ent.is_some_and(|ent| {
            ent.pdb_chains
                .values()
                .any(|r| r.resolved.is_some_and(|rc| rc.se3_op.is_some()))
        });
        is_homomer_slot || has_virtual_se3_mate
    });
    if !needs_guard {
        return None;
    }
    let candidates: Vec<EntityCandidateChains<'_>> = assignment
        .iter()
        .filter_map(|&(u, e)| {
            let cls = classes.get(u)?;
            let ent = entities.get(e)?;
            let mut ordered: Vec<(&str, u16, Option<ResolvedAssemblyChain>)> = ent
                .pdb_chains
                .iter()
                .map(|(ch, rec)| (ch.as_str(), rec.proximity_rank, rec.resolved))
                .collect();
            ordered.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
            let chains = ordered.into_iter().map(|(ch, _, rc)| (ch, rc)).collect();
            Some(EntityCandidateChains {
                entity_idx: e,
                required_copies: cls.chain_indices.len(),
                chains,
            })
        })
        .collect();
    Some(select_physically_connected_assembly_chains(
        p3d,
        &candidates,
        atoms_cache,
    ))
}

struct BipartiteAssembliesOutcome {
    shared: Vec<SharedPdbAssemblyDto>,
    resolved_assembly_chains: BTreeMap<(String, String), ResolvedAssemblyChain>,
    paralog_competition_diagnostics: Vec<ConstructDiagnosticItemDto>,
}

struct RankedSharedAssembly {
    dto: SharedPdbAssemblyDto,
    min_id: u8,
    min_cov: u8,
    direct_asu_mapped_chains: usize,
}

fn record_resolved_mappings_and_count_direct_asu(
    pdb_id: &str,
    entities: &[StemPolymerEntity],
    mappings: &[PdbSubunitMappingDto],
    resolved_chains: &mut BTreeMap<(String, String), ResolvedAssemblyChain>,
) -> usize {
    let mut direct_asu_mapped_chains = 0usize;
    for mapping in mappings {
        let resolved_opt = entities.iter().find_map(|ent| {
            ent.pdb_chains
                .get(&mapping.pdb_chain)
                .and_then(|r| r.resolved)
        });
        if let Some(rc) = resolved_opt {
            resolved_chains.insert((pdb_id.to_owned(), mapping.pdb_chain.clone()), rc);
            if rc.is_direct_asu_chain() {
                direct_asu_mapped_chains += 1;
            }
        } else {
            direct_asu_mapped_chains += 1;
        }
    }
    direct_asu_mapped_chains
}

fn build_ranked_shared_assembly(
    pdb_id: String,
    entities: &[StemPolymerEntity],
    mappings: Vec<PdbSubunitMappingDto>,
    resolved_chains: &mut BTreeMap<(String, String), ResolvedAssemblyChain>,
) -> RankedSharedAssembly {
    let direct_asu_mapped_chains = record_resolved_mappings_and_count_direct_asu(
        &pdb_id,
        entities,
        &mappings,
        resolved_chains,
    );
    let min_id = mappings.iter().map(|m| m.pct_id_1d).min().unwrap_or(0);
    let min_cov = mappings.iter().map(|m| m.cov_query).min().unwrap_or(0);
    let max_pct_id_1d = mappings.iter().map(|m| m.pct_id_1d).max().unwrap_or(0);
    let max_cov_query = mappings.iter().map(|m| m.cov_query).max().unwrap_or(0);
    let max_tm_score = mappings.iter().map(|m| m.tm_score).fold(0.0_f32, f32::max);
    RankedSharedAssembly {
        dto: SharedPdbAssemblyDto {
            pdb_id,
            subunit_mappings: mappings,
            max_pct_id_1d,
            max_cov_query,
            max_tm_score,
        },
        min_id,
        min_cov,
        direct_asu_mapped_chains,
    }
}

fn collect_bipartite_shared_pdb_assemblies(
    parsed_chains: &[ParsedFastaChain],
    per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    orig_chain_ids: Option<&[u32]>,
) -> BipartiteAssembliesOutcome {
    let num_chains = parsed_chains.len().max(per_chain_hits.num_chains());
    let (classes, chain_to_class) = build_query_equivalence_classes(parsed_chains, num_chains);
    let by_stem = ingest_hits_by_stem(parsed_chains, per_chain_hits, &chain_to_class, p3d_opt);
    let has_homomer_class = classes.iter().any(|c| c.chain_indices.len() >= 2);
    let expand_stems = if has_homomer_class && p3d_opt.is_some() {
        select_top_homomer_expansion_stems(&by_stem)
    } else {
        BTreeSet::new()
    };

    let mut match_ctx = SiblingMatchContext::default();
    let mut atoms_cache: BTreeMap<P3dChainId, Option<Vec<BackboneResidueAtoms>>> = BTreeMap::new();
    let mut ranked_shared: Vec<RankedSharedAssembly> = Vec::new();
    let mut resolved_chains: BTreeMap<(String, String), ResolvedAssemblyChain> = BTreeMap::new();
    let mut paralog_witnesses: BTreeMap<(usize, usize), ParalogWitness> = BTreeMap::new();
    let mut coassembled_distinct_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    for (pdb_id, stem_entities) in by_stem {
        let do_expand = expand_stems.contains(&pdb_id);
        let entities = canonicalize_and_optionally_expand_stem_entities(
            &pdb_id,
            stem_entities,
            do_expand,
            has_homomer_class,
            p3d_opt,
            &mut match_ctx,
        );
        let assignment = solve_entity_class_bipartite_matching(&classes, &entities);
        let allowed_opt = p3d_opt.and_then(|p3d| {
            filter_homomer_crystal_packing_chains(
                p3d,
                &classes,
                &entities,
                &assignment,
                &mut atoms_cache,
            )
        });
        let mappings = materialize_stem_subunit_mappings(
            &classes,
            &entities,
            &assignment,
            allowed_opt.as_ref(),
            orig_chain_ids,
        );
        let is_multichain = mappings.len() >= 2;
        if is_multichain {
            record_coassembled_distinct_pairs(
                &classes,
                &entities,
                &assignment,
                &mappings,
                orig_chain_ids,
                &mut coassembled_distinct_pairs,
            );
        }
        record_paralog_competition_witnesses(
            &pdb_id,
            &entities,
            &assignment,
            is_multichain,
            &mut paralog_witnesses,
        );
        if is_multichain {
            ranked_shared.push(build_ranked_shared_assembly(
                pdb_id,
                &entities,
                mappings,
                &mut resolved_chains,
            ));
        }
    }

    paralog_witnesses.retain(|pair, _| !coassembled_distinct_pairs.contains(pair));

    let shared = sort_and_truncate_shared_assemblies(ranked_shared);
    let kept_stems: BTreeSet<&str> = shared.iter().map(|a| a.pdb_id.as_str()).collect();
    resolved_chains.retain(|(pdb_id, _), _| kept_stems.contains(pdb_id.as_str()));

    let diags = build_paralog_competition_diagnostics(
        parsed_chains,
        &classes,
        paralog_witnesses,
        orig_chain_ids,
    );
    BipartiteAssembliesOutcome {
        shared,
        resolved_assembly_chains: resolved_chains,
        paralog_competition_diagnostics: diags,
    }
}

fn sort_and_truncate_shared_assemblies(
    mut ranked: Vec<RankedSharedAssembly>,
) -> Vec<SharedPdbAssemblyDto> {
    ranked.sort_by(|a, b| {
        b.dto
            .subunit_mappings
            .len()
            .cmp(&a.dto.subunit_mappings.len())
            .then_with(|| b.min_id.cmp(&a.min_id))
            .then_with(|| b.min_cov.cmp(&a.min_cov))
            .then_with(|| b.direct_asu_mapped_chains.cmp(&a.direct_asu_mapped_chains))
            .then_with(|| b.dto.max_pct_id_1d.cmp(&a.dto.max_pct_id_1d))
            .then_with(|| b.dto.max_cov_query.cmp(&a.dto.max_cov_query))
            .then_with(|| b.dto.max_tm_score.total_cmp(&a.dto.max_tm_score))
            .then_with(|| a.dto.pdb_id.cmp(&b.dto.pdb_id))
    });
    ranked.truncate(8);
    ranked.into_iter().map(|r| r.dto).collect()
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
    allowed_chains: Option<&BTreeMap<usize, BTreeSet<String>>>,
    orig_chain_ids: Option<&[u32]>,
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
        let allowed_set = allowed_chains.map(|m| m.get(&e));
        let mut filtered_chains: Vec<(&String, &StemChainRecord)> = ent
            .pdb_chains
            .iter()
            .filter(|(ch, _)| match allowed_set {
                None => true,
                Some(Some(set)) => set.contains(ch.as_str()),
                Some(None) => false,
            })
            .collect();
        filtered_chains.sort_unstable_by(|a, b| {
            a.1.proximity_rank
                .cmp(&b.1.proximity_rank)
                .then_with(|| a.0.cmp(b.0))
        });
        let copies = cls.chain_indices.len().min(filtered_chains.len());
        if copies == 0 {
            continue;
        }
        if copies == 1
            && let Some(rec) = ent.pdb_chains.get(&class_edge.pdb_chain)
            && allowed_set.is_none_or(|opt| opt.is_some_and(|s| s.contains(&class_edge.pdb_chain)))
        {
            let q_idx = cls.chain_indices[0];
            let hit = ent.chain_best.get(&q_idx).unwrap_or(class_edge);
            mappings.push(PdbSubunitMappingDto {
                query_chain_id: resolve_orig_chain_id(orig_chain_ids, q_idx),
                pdb_chain: class_edge.pdb_chain.clone(),
                template_accession: rec.accession.clone(),
                pct_id_1d: hit.pct_id_1d,
                cov_query: hit.cov_query,
                tm_score: hit.tm_score,
            });
            continue;
        }
        for (&q_idx, (pdb_chain, rec)) in cls.chain_indices.iter().zip(filtered_chains).take(copies)
        {
            let hit = ent.chain_best.get(&q_idx).unwrap_or(class_edge);
            mappings.push(PdbSubunitMappingDto {
                query_chain_id: resolve_orig_chain_id(orig_chain_ids, q_idx),
                pdb_chain: pdb_chain.clone(),
                template_accession: rec.accession.clone(),
                pct_id_1d: hit.pct_id_1d,
                cov_query: hit.cov_query,
                tm_score: hit.tm_score,
            });
        }
    }
    mappings.sort_by_key(|m| m.query_chain_id);
    mappings
}

fn record_coassembled_distinct_pairs(
    classes: &[QueryEquivalenceClass],
    entities: &[StemPolymerEntity],
    assignment: &[(usize, usize)],
    mappings: &[PdbSubunitMappingDto],
    orig_chain_ids: Option<&[u32]>,
    coassembled_distinct_pairs: &mut BTreeSet<(usize, usize)>,
) {
    let strong_materialized: Vec<(usize, usize)> = assignment
        .iter()
        .copied()
        .filter(|&(u, e)| {
            let Some(cls) = classes.get(u) else {
                return false;
            };
            let Some(edge) = entities.get(e).and_then(|ent| ent.class_best.get(&u)) else {
                return false;
            };
            if edge.pct_id_1d < 70 || edge.cov_query < 50 {
                return false;
            }
            cls.chain_indices.iter().any(|&q_idx| {
                let q_id = resolve_orig_chain_id(orig_chain_ids, q_idx);
                mappings.iter().any(|m| m.query_chain_id == q_id)
            })
        })
        .collect();
    for (idx_a, &(u, e_u)) in strong_materialized.iter().enumerate() {
        for &(v, e_v) in &strong_materialized[(idx_a + 1)..] {
            if u != v && e_u != e_v {
                coassembled_distinct_pairs.insert(if u < v { (u, v) } else { (v, u) });
            }
        }
    }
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
            // INV-D1-PARALOG-BIPARTITE-3: if paralogous class `v` is already assigned to its
            // own distinct polymer entity `e_v != e` in this same PDB complex (e.g., Hb alpha/beta
            // or Fab VH/VL), it is a co-assembling heteromer partner rather than a competing isoform.
            if assignment
                .iter()
                .any(|&(c, ent_idx)| c == v && ent_idx != e)
            {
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
    orig_chain_ids: Option<&[u32]>,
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
        let id_a = resolve_orig_chain_id(orig_chain_ids, idx_a);
        let id_b = resolve_orig_chain_id(orig_chain_ids, idx_b);
        let ((id_lo, lo_idx), (id_hi, hi_idx)) = if id_a <= id_b {
            ((id_a, idx_a), (id_b, idx_b))
        } else {
            ((id_b, idx_b), (id_a, idx_a))
        };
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
        let mut paralog_chain_ids: Vec<u32> = Vec::new();
        if let Some(cls_a) = classes.get(u_a) {
            paralog_chain_ids.extend(
                cls_a
                    .chain_indices
                    .iter()
                    .map(|&ci| resolve_orig_chain_id(orig_chain_ids, ci)),
            );
        }
        if let Some(cls_b) = classes.get(u_b) {
            paralog_chain_ids.extend(
                cls_b
                    .chain_indices
                    .iter()
                    .map(|&ci| resolve_orig_chain_id(orig_chain_ids, ci)),
            );
        }
        paralog_chain_ids.sort_unstable();
        paralog_chain_ids.dedup();
        let diag = ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::StructuralNovelty,
            AuditDiagnosticCode::ParalogousSubunitCompetition,
            format!(
                "Non-identical paralogous subunits Chain #{id_lo} ('{hdr_lo}') and Chain #{id_hi} ('{hdr_hi}') compete for the same PDB polymer entity {}_{} ({copy_noun}); subunits may represent mutually exclusive alternative isoforms rather than a simultaneous stoichiometric assembly.",
                wit.pdb_id, wit.pdb_chain
            ),
        )
        .with_chain_ids(paralog_chain_ids)
        .with_remediation(
            "Verify whether competing paralogs co-assemble simultaneously or partition them into separate isoform-specific sub-complex audits.",
        );
        rows.push(((id_lo, id_hi), diag));
    }
    rows.sort_by_key(|&(pair_ids, _)| pair_ids);
    rows.into_iter().map(|(_, d)| d).collect()
}
