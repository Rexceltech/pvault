//! Multimer PDB Stem Resolution, Template Catalog Union, & Heteromer/Homomer Augmentation.

use super::complex_novelty::{
    PolymerEntityKey, StemPolymerEntity, build_query_equivalence_classes_for_indices, tm_milli_i32,
};
use super::{
    MAX_AUGMENT_EVAL_CIDS_PER_CLASS, MAX_CATALOG_STEMS_FOR_NOVELTY, MAX_CLUSTER_INTERSECTED_PDBS,
    MAX_CLUSTERS_PER_CLASS_FOR_PDB_JOIN, MAX_HOMOMER_AUGMENT_PDBS, MAX_HOMOMER_EXPANSION_STEMS,
    MAX_P1D_FALLBACK_HITS_PER_CLASS, MAX_P1D_FALLBACK_STEMS_PER_CLASS,
    MAX_P1D_FALLBACK_STEMS_PER_HIT, MAX_STEM_ENTITY_EXPANSION_TOP_PDBS, MAX_STEM_PREFIX_CHAINS,
    passes_monomer_pdb_novelty_floor,
};
use crate::chain_eval::frames::{
    ResolvedTemplateCatalog, is_low_complexity_sequence,
    is_unmodeled_or_low_complexity_p3d_chain_with_table,
};
use pvault_core::types::{P3dChainId, RawChainAssemblyMeta, SeqId, StructureSource};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::StructureVaultSearchExt;
use pvault_query::service::colabfold::template_resolver::{
    P1dFallbackSpec, SeqHashProbePolicy, for_each_p1d_hit_with_seq_hash_siblings,
    for_each_seq_hash_p3d_candidate, search_p1d_homolog_cids,
};
use pvault_query::service::colabfold::{
    ChainClusterHitCsr, ChainStructuralHitCsr, hit_raw_accession_source, passes_template_hit_gate,
    split_colabfold_template_and_chain,
};
use pvault_query::service::structure3d::{
    MonomerAssemblyPreference, MonomerAuthorityTier, TemplatePostIdentityTieKey, TemplateRankKey,
    TemplateRankingPolicy,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader};
use pvault_storage::taxonomy::TaxPvtaxView;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

/// Cohesive input bundle for [`AuditSvc::union_resolved_template_catalog_into_novelty_hits`].
pub(crate) struct NoveltyCatalogUnionInput<'a> {
    pub(crate) p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub(crate) tax_opt: Option<&'a TaxPvtaxView>,
    pub(crate) prepared: &'a [crate::chain_eval::PreparedChainState],
    pub(crate) cargo_chains: &'a [ParsedFastaChain],
    pub(crate) catalog: &'a ResolvedTemplateCatalog,
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) novelty_core_spans: &'a [Option<pvault_core::types::ConstructSpan1>],
}

/// Cohesive read-only input bundle for [`AuditSvc::augment_multimer_hits_with_cluster_pdb_intersection`].
pub(crate) struct MultimerClusterPdbAugmentInput<'a> {
    pub(crate) p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub(crate) prepared: &'a [crate::chain_eval::PreparedChainState],
    pub(crate) chains: &'a [ParsedFastaChain],
    pub(crate) primary_clusters: &'a ChainClusterHitCsr,
    pub(crate) novelty_core_spans: &'a [Option<pvault_core::types::ConstructSpan1>],
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn augment_multimer_hits_with_cluster_pdb_intersection(
        self,
        input: &MultimerClusterPdbAugmentInput<'_>,
        per_chain_hits: &mut ChainStructuralHitCsr,
        unrebased_cargo_cov_query: &mut BTreeMap<(u32, P3dChainId), u8>,
    ) {
        let p3d = input.p3d;
        let prepared = input.prepared;
        let chains = input.chains;
        let primary_clusters = input.primary_clusters;
        let novelty_core_spans = input.novelty_core_spans;
        let valid_indices: Vec<usize> = (0..chains.len().min(prepared.len()))
            .filter(|&idx| prepared[idx].is_full_protein())
            .collect();
        if valid_indices.len() < 2 {
            return;
        }
        let classes = valid_query_classes_for_indices(chains, &valid_indices);
        if classes.is_empty() {
            return;
        }

        let mut class_ranked_maps: Vec<BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)>> = classes
            .iter()
            .map(|c_indices| {
                collect_class_experimental_pdb_map(
                    self,
                    p3d,
                    chains,
                    c_indices,
                    primary_clusters,
                    per_chain_hits,
                )
            })
            .collect();

        // INV-TEMPLATE-UNIFIED-RESOLVER-1 / INV-D3-P1D-MULTIMER-FALLBACK-2: single-pass bounded
        // `.p3d.p1d` fallback — zero overhead on solved/exact complexes where `per_chain_hits` or
        // exact rank-0 `BySeqHash`/95%-ID stems already cover all equivalence classes with distinct
        // `P3dChainId`s, while still rescuing novel and point-mutated SP-prepended heteromers in
        // ONE pass (retiring the legacy second-chance `.p3d.p1d` refinement block).
        let needs_p1d_fallback = if classes.len() >= 2 {
            !has_any_shared_pdb_stem(&class_ranked_maps)
                || (!has_already_solved_exact_shared_stem_in_hits(p3d, &classes, per_chain_hits)
                    && !has_all_class_distinct_rank0_stem(&class_ranked_maps))
        } else {
            class_ranked_maps.first().is_some_and(BTreeMap::is_empty)
        };
        if needs_p1d_fallback {
            augment_class_pdb_maps_with_p1d_fallback(p3d, chains, &classes, &mut class_ranked_maps);
        }

        let class_pdb_maps: Vec<BTreeMap<[u8; 4], P3dChainId>> = class_ranked_maps
            .into_iter()
            .map(|ranked| {
                ranked
                    .into_iter()
                    .map(|(pdb_id, (_, cid))| (pdb_id, cid))
                    .collect()
            })
            .collect();

        let existing_cids_per_class =
            collect_common_existing_cids_per_class(&classes, per_chain_hits);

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

        let _ = evaluate_and_merge_class_proposals_by_exact_cargo(
            p3d,
            chains,
            &classes,
            &proposed_cids,
            novelty_core_spans,
            per_chain_hits,
            unrebased_cargo_cov_query,
        );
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
        input: &NoveltyCatalogUnionInput<'_>,
        unrebased_cargo_cov_query: &mut BTreeMap<(u32, P3dChainId), u8>,
    ) -> Option<ChainStructuralHitCsr> {
        let valid_indices: Vec<usize> = (0..input.cargo_chains.len().min(input.prepared.len()))
            .filter(|&idx| {
                input.prepared[idx].is_full_protein()
                    && !is_low_complexity_sequence(&input.cargo_chains[idx].residues)
            })
            .collect();
        if valid_indices.is_empty() {
            return None;
        }
        if valid_indices.len() == 1 {
            return union_monomer_catalog_hits(input, valid_indices[0], unrebased_cargo_cov_query);
        }
        union_multimer_catalog_hits(input, &valid_indices, unrebased_cargo_cov_query)
    }
}

pub(crate) use pvault_core::types::parse_pdb_id_4_upper;

pub(crate) fn parse_experimental_pdb_id_4(raw_acc: &str, chain_id: u32) -> Option<[u8; 4]> {
    if raw_acc.is_empty()
        || raw_acc
            .get(..3)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("AF-"))
    {
        return None;
    }
    let (stem, _) = split_colabfold_template_and_chain(raw_acc, chain_id);
    parse_pdb_id_4_upper(&stem)
}

/// Extracted quality metrics for an experimental `.p3d` chain (`in_assembly1`, `span_len`,
/// `resolution_nulls_last`) shared across multimer and template catalog rankers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct P3dExpChainQuality {
    pub(crate) in_assembly1: bool,
    pub(crate) span_len: u16,
    pub(crate) resolution_nulls_last: u16,
}

impl P3dExpChainQuality {
    /// Extracts quality metrics for `cid` iff its `.p3d` source is experimental.
    #[inline]
    #[must_use]
    pub(crate) fn from_view(
        view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
        cid: P3dChainId,
    ) -> Option<Self> {
        let soa = view.soa_3d();
        let c_idx = cid.get() as usize;
        if !soa
            .source(c_idx)
            .is_some_and(StructureSource::is_experimental)
        {
            return None;
        }
        let in_assembly1 = soa
            .chain_assembly_meta(c_idx)
            .is_some_and(RawChainAssemblyMeta::in_assembly1);
        let span_len = view.chains().get(c_idx).map_or(0, |c| c.span_len);
        let resolution_nulls_last = soa.resolution(c_idx).map_or(
            u16::MAX,
            pvault_core::types::ExperimentalResolution::hundredths,
        );
        Some(Self {
            in_assembly1,
            span_len,
            resolution_nulls_last,
        })
    }
}

fn valid_query_classes_for_indices(
    chains: &[ParsedFastaChain],
    valid_indices: &[usize],
) -> Vec<Vec<usize>> {
    build_query_equivalence_classes_for_indices(chains, valid_indices.iter().copied())
        .into_iter()
        .map(|cls| cls.chain_indices)
        .collect()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ClassPdbRepRank {
    pub(crate) cluster_rank: u16,
    pub(crate) inv_in_assembly1: core::cmp::Reverse<bool>,
    pub(crate) inv_span_len: core::cmp::Reverse<u16>,
    pub(crate) resolution_nulls_last: u16,
    pub(crate) chain_id: u32,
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
    let Some(q) = P3dExpChainQuality::from_view(&view, cid) else {
        return;
    };
    let rank = ClassPdbRepRank {
        cluster_rank,
        inv_in_assembly1: core::cmp::Reverse(q.in_assembly1),
        inv_span_len: core::cmp::Reverse(q.span_len),
        resolution_nulls_last: q.resolution_nulls_last,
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
    chains: &[ParsedFastaChain],
    chain_indices: &[usize],
    primary_clusters: &ChainClusterHitCsr,
    per_chain_hits: &ChainStructuralHitCsr,
) -> BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> {
    let packed_table = p3d.packed_residue_table();
    let mut ranked: BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)> = BTreeMap::new();
    for &c_idx in chain_indices {
        for hit in per_chain_hits.hits_for_chain(c_idx) {
            if let Some(cid) = P3dChainId::new(hit.chain_id)
                && let Some(pdb_id) =
                    parse_experimental_pdb_id_4(hit_raw_accession_source(hit), hit.chain_id)
            {
                // INV-W9-SOLVED-TIER-BIDIR-4: restrict `cluster_rank == 0` strictly to
                // bidirectional `AlreadySolved` direct hits so homologs/fragments (rank 1)
                // never falsely short-circuit bounded `.p3d.p1d` fallback.
                let hit_rank = u16::from(
                    !crate::solved_tier::SolvedTemplateTier::classify_experimental(
                        crate::solved_tier::TemplateCoverageMetrics::from_p3d_hit(hit),
                    )
                    .is_already_solved(),
                );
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
        for_each_seq_hash_p3d_candidate(
            p3d,
            &chains[c_idx].residues,
            SeqHashProbePolicy::raw_and_sp_mature(None),
            |cid| {
                if let Some(sid) = SeqId::new(cid.get())
                    && let Ok(acc) = p3d.metadata().get_accession(sid)
                    && let Some(pdb_id) = parse_experimental_pdb_id_4(&acc, cid.get())
                {
                    upsert_class_pdb_rep(p3d, packed_table.as_ref(), &mut ranked, pdb_id, cid, 0);
                }
            },
        );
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
            let c_rank = u16::try_from(rank_idx.saturating_add(2)).unwrap_or(u16::MAX);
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
}

fn has_any_shared_pdb_stem<V>(class_pdb_maps: &[BTreeMap<[u8; 4], V>]) -> bool {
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

/// Shared stem-intersection + distinct-`P3dChainId` predicate across `num_classes >= 2`
/// equivalence classes: returns `true` iff at least one stem appears in every class AND maps to
/// `>= num_classes` distinct `P3dChainId`s across classes.
fn has_shared_stem_with_distinct_cids<F>(num_classes: usize, mut for_each_in_class: F) -> bool
where
    F: FnMut(usize, &mut dyn FnMut([u8; 4], u32)),
{
    if num_classes < 2 {
        return false;
    }
    let mut shared: Option<BTreeSet<[u8; 4]>> = None;
    let mut stem_distinct_cids: BTreeMap<[u8; 4], BTreeSet<u32>> = BTreeMap::new();
    for class_idx in 0..num_classes {
        let mut cls_stems: BTreeSet<[u8; 4]> = BTreeSet::new();
        for_each_in_class(class_idx, &mut |pdb_id, raw_cid| {
            cls_stems.insert(pdb_id);
            stem_distinct_cids
                .entry(pdb_id)
                .or_default()
                .insert(raw_cid);
        });
        shared = Some(match shared {
            None => cls_stems,
            Some(prev) => prev.intersection(&cls_stems).copied().collect(),
        });
        if shared.as_ref().is_none_or(BTreeSet::is_empty) {
            return false;
        }
    }
    shared.is_some_and(|stems| {
        stems.iter().any(|pdb_id| {
            stem_distinct_cids
                .get(pdb_id)
                .is_some_and(|cids| cids.len() >= num_classes)
        })
    })
}

/// Returns `true` iff `class_ranked_maps` (`len >= 2`) contains at least one experimental PDB
/// stem present at `cluster_rank == 0` (exact `BySeqHash` or `>= 95% ID / >= 90% cov` direct hit)
/// in **every** equivalence class with `>= class_ranked_maps.len()` distinct `P3dChainId`s across
/// classes (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
pub(crate) fn has_all_class_distinct_rank0_stem(
    class_ranked_maps: &[BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)>],
) -> bool {
    has_shared_stem_with_distinct_cids(class_ranked_maps.len(), |cls_idx, emit| {
        for (&pdb_id, &(rank, cid)) in &class_ranked_maps[cls_idx] {
            if rank.cluster_rank == 0 {
                emit(pdb_id, cid.get());
            }
        }
    })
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
    for_each_p1d_hit_with_seq_hash_siblings(p3d, hit_cid, |cid| {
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
    });
    hit_stems
}

fn augment_class_pdb_maps_with_p1d_fallback(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chains: &[ParsedFastaChain],
    classes: &[Vec<usize>],
    class_ranked_maps: &mut [BTreeMap<[u8; 4], (ClassPdbRepRank, P3dChainId)>],
) {
    if p3d.companion_p1d().index_view().syncmer_index().is_none() {
        return;
    }
    let packed_table = p3d.packed_residue_table();
    for (u, c_indices) in classes.iter().enumerate() {
        let Some(&rep_idx) = c_indices.iter().min_by(|&&a, &&b| {
            let key_a = (
                chains[a].residues.first() != Some(&pvault_core::types::Residue::M),
                chains[a].residues.as_slice(),
            );
            let key_b = (
                chains[b].residues.first() != Some(&pvault_core::types::Residue::M),
                chains[b].residues.as_slice(),
            );
            key_a.cmp(&key_b)
        }) else {
            continue;
        };
        let hit_cids =
            search_p1d_homolog_cids(p3d, &chains[rep_idx].residues, P1dFallbackSpec::default());
        if hit_cids.is_empty() {
            continue;
        }

        let ranked = &mut class_ranked_maps[u];
        let mut experimental_hits_used = 0usize;
        let mut added_from_p1d = 0usize;
        for hit_cid in hit_cids {
            if experimental_hits_used >= MAX_P1D_FALLBACK_HITS_PER_CLASS
                || added_from_p1d >= MAX_P1D_FALLBACK_STEMS_PER_CLASS
            {
                break;
            }
            let hit_stems =
                collect_experimental_stems_for_p1d_hit(p3d, packed_table.as_ref(), hit_cid);
            if hit_stems.is_empty() {
                // Skip AFDB/ESM-only hits without consuming the experimental-yielding hit cap.
                continue;
            }
            experimental_hits_used += 1;
            let hit_rank =
                u16::try_from(experimental_hits_used.saturating_add(1)).unwrap_or(u16::MAX);
            for (pdb_id, (_, cid)) in hit_stems {
                let is_new = !ranked.contains_key(&pdb_id);
                if is_new && added_from_p1d >= MAX_P1D_FALLBACK_STEMS_PER_CLASS {
                    break;
                }
                upsert_class_pdb_rep(p3d, packed_table.as_ref(), ranked, pdb_id, cid, hit_rank);
                if is_new && ranked.contains_key(&pdb_id) {
                    added_from_p1d += 1;
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct MonomerNoveltyHitRankKey {
    coverage_tier: crate::solved_tier::MonomerFullCoverageTier,
    authority: MonomerAuthorityTier,
    tie: TemplatePostIdentityTieKey,
    tm_milli: core::cmp::Reverse<i32>,
    chain_id: u32,
}

fn monomer_novelty_hit_rank_key(
    hit: &P3dStructuralSearchHitDto,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    tax_opt: Option<&TaxPvtaxView>,
) -> MonomerNoveltyHitRankKey {
    let view = p3d.index_view();
    let policy = TemplateRankingPolicy {
        p3d_reader: p3d,
        tax_reader: tax_opt,
        monomer_pref: MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
    };
    let rk = TemplateRankKey::from_novelty_structural_hit(hit, Some(&view), Some(policy));
    MonomerNoveltyHitRankKey {
        coverage_tier: crate::solved_tier::MonomerFullCoverageTier::classify_experimental(
            crate::solved_tier::TemplateCoverageMetrics::from_p3d_hit(hit),
        ),
        authority: rk.monomer_authority_tier(),
        tie: rk.post_identity_tie_key(),
        tm_milli: core::cmp::Reverse(
            hit.tm_score
                .filter(|v| v.is_finite())
                .map_or(-1, tm_milli_i32),
        ),
        chain_id: hit.chain_id,
    }
}

/// Returns `true` iff `hit` is a valid, clean (experimental, non-unmodeled, non-low-complexity)
/// wwPDB chain meeting the bidirectional [`crate::solved_tier::SolvedTemplateTier::AlreadySolved`]
/// bar (`INV-W9-SOLVED-TIER-BIDIR-4`, `INV-W4C-TEMPLATE-CATALOG-3`).
pub(crate) fn is_solved_experimental_hit(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    packed_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    hit: &P3dStructuralSearchHitDto,
) -> bool {
    if !passes_monomer_pdb_novelty_floor(hit)
        || !crate::solved_tier::SolvedTemplateTier::classify_experimental(
            crate::solved_tier::TemplateCoverageMetrics::from_p3d_hit(hit),
        )
        .is_already_solved()
    {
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
    input: &NoveltyCatalogUnionInput<'_>,
    chain_idx: usize,
    unrebased_cargo_cov_query: &mut BTreeMap<(u32, P3dChainId), u8>,
) -> Option<ChainStructuralHitCsr> {
    let p3d = input.p3d;
    let tax_opt = input.tax_opt;
    let cargo_chains = input.cargo_chains;
    let catalog = input.catalog;
    let per_chain_hits = input.per_chain_hits;
    let core_span_opt = input.novelty_core_spans.get(chain_idx).copied().flatten();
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
        let mut prim_hits: Vec<P3dStructuralSearchHitDto> = p3d
            .evaluate_direct_template_candidates_with_3di(
                &cargo_chains[chain_idx].residues,
                None,
                &[prim],
            )
            .into_iter()
            .filter(passes_template_hit_gate)
            .collect();
        crate::record_unrebased_cargo_cov_query(unrebased_cargo_cov_query, chain_idx, &prim_hits);
        if let Some(core_span) = core_span_opt {
            crate::rebase_structural_hits_cov_query_to_core_span(&mut prim_hits, core_span);
        }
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
            let mut sec_hits: Vec<P3dStructuralSearchHitDto> = p3d
                .evaluate_direct_template_candidates_with_3di(
                    &cargo_chains[chain_idx].residues,
                    None,
                    &secondary_cids,
                )
                .into_iter()
                .filter(passes_template_hit_gate)
                .collect();
            crate::record_unrebased_cargo_cov_query(
                unrebased_cargo_cov_query,
                chain_idx,
                &sec_hits,
            );
            if let Some(core_span) = core_span_opt {
                crate::rebase_structural_hits_cov_query_to_core_span(&mut sec_hits, core_span);
            }
            evaluated.extend(sec_hits);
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
            merged.sort_by_key(|h| monomer_novelty_hit_rank_key(h, p3d, tax_opt));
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
    prepared: &[crate::chain_eval::PreparedChainState],
    cargo_chains: &[ParsedFastaChain],
    per_chain_hits: &ChainStructuralHitCsr,
) -> bool {
    let valid_indices: Vec<usize> = (0..cargo_chains.len().min(prepared.len()))
        .filter(|&idx| {
            prepared[idx].is_full_protein()
                && !is_low_complexity_sequence(&cargo_chains[idx].residues)
        })
        .collect();
    if valid_indices.len() < 2 {
        return false;
    }
    let classes = valid_query_classes_for_indices(cargo_chains, &valid_indices);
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
    has_shared_stem_with_distinct_cids(classes.len(), |cls_idx, emit| {
        for &c_idx in &classes[cls_idx] {
            for hit in per_chain_hits.hits_for_chain(c_idx) {
                if crate::solved_tier::SolvedTemplateTier::classify_experimental(
                    crate::solved_tier::TemplateCoverageMetrics::from_p3d_hit(hit),
                )
                .is_already_solved()
                    && let Some(pdb_id) =
                        parse_experimental_pdb_id_4(hit_raw_accession_source(hit), hit.chain_id)
                    && let Some(cid) = P3dChainId::new(hit.chain_id)
                    && soa
                        .source(cid.get() as usize)
                        .is_some_and(StructureSource::is_experimental)
                    && !is_unmodeled_or_low_complexity_p3d_chain_with_table(
                        packed_table.as_ref(),
                        cid,
                    )
                {
                    emit(pdb_id, hit.chain_id);
                }
            }
        }
    })
}

fn select_permutation_invariant_catalog_stems(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[Vec<usize>],
    catalog: &ResolvedTemplateCatalog,
) -> Vec<[u8; 4]> {
    let view = p3d.index_view();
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
                let (Some(pdb_id), Some(q)) = (
                    stem_for_p3d_chain_id(p3d, cid),
                    P3dExpChainQuality::from_view(&view, cid),
                ) else {
                    continue;
                };
                let slot = stem_classes
                    .entry(pdb_id)
                    .or_insert_with(|| (BTreeSet::new(), false, 0, u16::MAX));
                slot.0.insert(u);
                slot.1 |= q.in_assembly1;
                slot.2 = slot.2.max(q.span_len);
                slot.3 = slot.3.min(q.resolution_nulls_last);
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

fn collect_common_existing_cids_per_class(
    classes: &[Vec<usize>],
    per_chain_hits: &ChainStructuralHitCsr,
) -> Vec<BTreeSet<u32>> {
    classes
        .iter()
        .map(|c_indices| {
            let mut common: Option<BTreeSet<u32>> = None;
            for &c_idx in c_indices {
                let ids: BTreeSet<u32> = per_chain_hits
                    .hits_for_chain(c_idx)
                    .iter()
                    .map(|h| h.chain_id)
                    .collect();
                common = Some(match common {
                    None => ids,
                    Some(prev) => prev.intersection(&ids).copied().collect(),
                });
            }
            common.unwrap_or_default()
        })
        .collect()
}

fn build_multimer_catalog_proposals(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    classes: &[Vec<usize>],
    catalog: &ResolvedTemplateCatalog,
    per_chain_hits: &ChainStructuralHitCsr,
    admitted_stems: &[[u8; 4]],
) -> Vec<Vec<P3dChainId>> {
    let existing_per_class = collect_common_existing_cids_per_class(classes, per_chain_hits);
    let mut proposals: Vec<Vec<P3dChainId>> = vec![Vec::new(); classes.len()];
    for (u, c_indices) in classes.iter().enumerate() {
        let mut class_cids: Vec<P3dChainId> = Vec::new();
        for &c_idx in c_indices {
            if let Some(entry) = catalog.entries.get(c_idx).and_then(Option::as_ref) {
                class_cids.extend_from_slice(&entry.experimental_cids);
            }
        }
        class_cids.sort_unstable_by_key(|c| c.get());
        class_cids.dedup();
        for cid in class_cids {
            push_unique_bounded_cid(&mut proposals[u], &existing_per_class[u], cid);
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
    input: &NoveltyCatalogUnionInput<'_>,
    valid_indices: &[usize],
    unrebased_cargo_cov_query: &mut BTreeMap<(u32, P3dChainId), u8>,
) -> Option<ChainStructuralHitCsr> {
    let p3d = input.p3d;
    let cargo_chains = input.cargo_chains;
    let catalog = input.catalog;
    let per_chain_hits = input.per_chain_hits;
    let classes = valid_query_classes_for_indices(cargo_chains, valid_indices);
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

    let mut merged = per_chain_hits.clone();
    if !evaluate_and_merge_class_proposals_by_exact_cargo(
        p3d,
        cargo_chains,
        &classes,
        &proposals,
        input.novelty_core_spans,
        &mut merged,
        unrebased_cargo_cov_query,
    ) {
        return None;
    }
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

/// Evaluates proposed `.p3d` CIDs once per exact distinct `cargo_chain.residues` sub-group inside
/// each biological equivalence class (`RW-13`, `INV-5`), preventing ±1 coordinate shifts when a
/// class contains a 1-aa `Met1`-delta pair (`His6-TEV-GFP(2..238)` + `StrepII-GFP(1..238)`).
fn evaluate_and_merge_class_proposals_by_exact_cargo(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chains: &[ParsedFastaChain],
    classes: &[Vec<usize>],
    proposed_cids: &[Vec<P3dChainId>],
    novelty_core_spans: &[Option<pvault_core::types::ConstructSpan1>],
    per_chain_hits: &mut ChainStructuralHitCsr,
    unrebased_cargo_cov_query: &mut BTreeMap<(u32, P3dChainId), u8>,
) -> bool {
    let num_chains = chains.len();
    let mut extra_per_chain: Vec<Vec<P3dStructuralSearchHitDto>> = vec![Vec::new(); num_chains];
    let mut any_added = false;
    for (u, cids) in proposed_cids.iter().enumerate() {
        if cids.is_empty() {
            continue;
        }
        let sub_groups =
            crate::sibling_assembly::group_indices_by_exact_residues(&classes[u], |idx| {
                chains[idx].residues.as_slice()
            });
        for (sub_rep, members) in sub_groups {
            let mut evaluated: Vec<P3dStructuralSearchHitDto> = p3d
                .evaluate_direct_template_candidates_with_3di(&chains[sub_rep].residues, None, cids)
                .into_iter()
                .filter(passes_template_hit_gate)
                .collect();
            if evaluated.is_empty() {
                continue;
            }
            for &m in &members {
                crate::record_unrebased_cargo_cov_query(unrebased_cargo_cov_query, m, &evaluated);
            }
            if let Some(core_span) = novelty_core_spans.get(sub_rep).copied().flatten() {
                crate::rebase_structural_hits_cov_query_to_core_span(&mut evaluated, core_span);
            }
            any_added = true;
            for &m in members.iter().skip(1) {
                extra_per_chain[m].clone_from(&evaluated);
            }
            extra_per_chain[sub_rep] = evaluated;
        }
    }
    if !any_added {
        return false;
    }
    let mut rebuilt = ChainStructuralHitCsr::with_chain_capacity(num_chains);
    for (c_idx, extra) in extra_per_chain.into_iter().enumerate() {
        let mut merged = per_chain_hits.hits_for_chain(c_idx).to_vec();
        if !extra.is_empty() {
            let mut seen: BTreeSet<u32> = merged.iter().map(|h| h.chain_id).collect();
            for hit in extra {
                if seen.insert(hit.chain_id) {
                    merged.push(hit);
                }
            }
        }
        rebuilt.push_chain_hits(merged);
    }
    *per_chain_hits = rebuilt;
    true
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
    let mut ranked: Vec<HomomerPdbRankCandidate> = Vec::new();
    for (&pdb_id, &cid) in class0_pdbs {
        let c_idx = cid.get() as usize;
        let (Some(meta), Some(q)) = (
            soa.chain_assembly_meta(c_idx),
            P3dExpChainQuality::from_view(&view, cid),
        ) else {
            continue;
        };
        if !meta.has_assembly1_meta() || meta.assembly1_homomer_copies < 2 {
            continue;
        }
        let copies = meta.assembly1_homomer_copies;
        ranked.push(HomomerPdbRankCandidate {
            inv_meets_stoich: core::cmp::Reverse(copies >= required_copies),
            inv_matched_copies: core::cmp::Reverse(copies.min(required_copies)),
            inv_in_assembly1: core::cmp::Reverse(q.in_assembly1),
            inv_span_len: core::cmp::Reverse(q.span_len),
            res_nulls_last: q.resolution_nulls_last,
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

pub(super) fn enumerate_stem_prefix_chains(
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

pub(super) fn select_top_homomer_expansion_stems(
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
                max_tm = max_tm.max(edge.tm_score.map_or(0, tm_milli_i32));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pdb_id_4_upper_and_experimental_pdb_id_4_validation() {
        assert_eq!(parse_pdb_id_4_upper("1n8z"), Some(*b"1N8Z"));
        assert_eq!(parse_pdb_id_4_upper("2FOU"), Some(*b"2FOU"));
        assert_eq!(parse_pdb_id_4_upper("1N8"), None);
        assert_eq!(parse_pdb_id_4_upper("1N8Z_A"), None);
        assert_eq!(parse_pdb_id_4_upper("1N-Z"), None);

        assert_eq!(parse_experimental_pdb_id_4("1n8z_A", 1), Some(*b"1N8Z"));
        assert_eq!(parse_experimental_pdb_id_4("AF-P04637-F1", 1), None);
        assert_eq!(parse_experimental_pdb_id_4("", 1), None);
    }

    #[test]
    fn p3d_exp_chain_quality_from_view_filters_non_experimental_and_extracts_fields() {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, Residue, TaxId};
        use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("q.p3d");
        let res = vec![Residue::A; 32];
        let pi = std::f32::consts::PI;
        let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
        let s3 = extract_3di_sequence(&atoms);

        let mut w = StructureVaultWriter::new();
        w.add_chain(P3dChainInput {
            accession: "1N8Z_A".to_owned(),
            secondary_accession: None,
            description: "exp".to_owned(),
            tax_id: TaxId::new(9606),
            residues: res.clone(),
            span: CanonicalSpan0::from_raw(0, 32).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(2.15),
            source: StructureSource::WwPdb,
            col0_quality_q: 20,
            col1_worst_quality_q: 20,
            states_3di: s3.clone(),
            state0_frame: frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add exp");
        w.add_chain(P3dChainInput {
            accession: "AF-P04637-F1".to_owned(),
            secondary_accession: None,
            description: "afdb".to_owned(),
            tax_id: TaxId::new(9606),
            residues: res,
            span: CanonicalSpan0::from_raw(0, 32).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 90,
            states_3di: s3,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add afdb");
        w.finish(&path).expect("finish");

        let reader = StructureVaultReader::open(LocalP3dMmapStorage::open(&path).expect("mmap"))
            .expect("open");
        let view = reader.index_view();
        let exp_q = P3dExpChainQuality::from_view(&view, P3dChainId::new(0).expect("c0"))
            .expect("exp quality");
        assert_eq!(exp_q.span_len, 32);
        assert_eq!(exp_q.resolution_nulls_last, 215);
        assert!(P3dExpChainQuality::from_view(&view, P3dChainId::new(1).expect("c1")).is_none());
    }
}
