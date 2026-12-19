//! Multi-Chain `ResolvedTemplateCatalog` Construction & Phase-C Reconciliation.

use super::FreshChainSpineBuildSpec;
use super::interfaces::AssemblyInterfaceMaskInput;
use super::templates::{
    AuxiliaryAfdbCacheHint, AuxiliaryAfdbReconcileSpec, HeaderTemplatePin, exact_target_cov_pct,
    precomputed_template_matches_pdb_id, resolve_cassette_aware_sp_cleavage_pos,
};
use crate::ExactMemberAnchor;
use crate::chain_eval::frames::{
    ParentAnchoredTemplateTarget, ParentTemplateSourceOverride, PreparedChainState,
    ResolvedChainTemplateEntry, ResolvedTemplateCatalog, TemplateCatalogBuildInput,
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_packed,
    is_unmodeled_or_low_complexity_p3d_chain_with_table,
    is_unmodeled_or_low_complexity_p3d_template,
};
use crate::dto::ConstructNoveltyStatus;
use crate::multimer::{P3dExpChainQuality, parse_pdb_id_4_upper};
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::{DualTrackTemplateResolveSpec, ResolvedDualTrackTemplates};
use pvault_core::biophysics::SignalPeptideOverride;
use pvault_core::types::{ClusterId, Construct, P3dChainId, Residue, SeqHash64, StructureSource};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::service::VaultService;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{MonomerAssemblyPreference, TemplateRankKey};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::collections::BTreeMap;

/// Maximum experimental `.p3d` chains retained per chain inside [`ResolvedTemplateCatalog`]
/// (`primary_exp_cid` unconditionally reserved in slot 0, `INV-W4C-TEMPLATE-CATALOG-3`).
const MAX_CATALOG_EXP_CIDS_PER_CHAIN: usize = 16;

/// Winning Stage-5 `AlreadySolved` experimental `.p3d` chain candidate for Phase C template
/// reconciliation (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-W9-TEMPLATE-RANK-ISOLATION-6`).
///
/// Strictly sourced from Stage-5 `AlreadySolved` `top_asm.subunit_mappings`: preserves single-chain
/// monomer full-length solved promotion (`INV-W6-NOVELTY-SSOT-3`) and co-resolved `>= 2`-chain
/// multimer `SharedAssembly` promotion while retiring `PerChainMonomerFallback` so unrelated chains
/// in `NovelComplex` multimers (e.g. `Lysozyme:p53`) never drift from their Phase-A monomer template.
#[derive(Copy, Clone, Debug)]
pub(super) struct SolvedTemplatePromotionTarget {
    pub(super) source_cid: P3dChainId,
    pub(super) pdb_id: [u8; 4],
}

impl SolvedTemplatePromotionTarget {
    #[inline]
    #[must_use]
    fn pdb_id_str(&self) -> &str {
        core::str::from_utf8(&self.pdb_id).unwrap_or("")
    }
}

/// Evaluated Stage-5 solved experimental candidate selected across a `cargo_partition`
/// equivalence class (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-5`).
struct BestSolvedPromotionCandidate {
    target: SolvedTemplatePromotionTarget,
    arc: std::sync::Arc<PrecomputedCluster3d>,
    eff_cov: u8,
    pct_id_1d: u8,
    rank_key: TemplateRankKey,
}

/// Modeled-atom coverage tolerance (percentage points) allowing a Stage-5 `AlreadySolved`
/// co-complex or exact monomer chain with minor flexible-loop density gaps to supersede a
/// different experimental PDB crystal (`INV-PR1-TEMPLATE-AUTHORITY-1`).
const SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT: u8 = 10;

/// Cohesive parameter bundle for [`AuditSvc::build_fresh_catalog_entry`].
struct FreshCatalogEntrySpec<'a> {
    cargo_chain: &'a ParsedFastaChain,
    leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe,
    header_override: Option<&'a str>,
    target_cid: Option<ClusterId>,
    exact_anchor: Option<ExactMemberAnchor>,
    primary_cluster_hits: &'a [pvault_query::reader::search::TransitiveClusterHit],
    structural_hits: &'a [P3dStructuralSearchHitDto],
    parent_target: Option<&'a ParentAnchoredTemplateTarget>,
    is_monomer: bool,
    monomer_pref: MonomerAssemblyPreference,
    multimer_has_shared_exact: bool,
}

/// Groups active chain indices by exact `(cargo_residues, parent_ref_hash, parent_source_override)`
/// so cargo-identical multimer subunits bound to distinct parents never share Phase A templates
/// (`INV-W14B-PARENT-3D-ANCHOR-SSOT-1`).
fn group_indices_by_cargo_and_parent(
    active_members: &[usize],
    prepared: &[PreparedChainState],
    parent_targets: &[Option<ParentAnchoredTemplateTarget>],
) -> Vec<(usize, Vec<usize>)> {
    let parent_key = |idx: usize| -> Option<(SeqHash64, ParentTemplateSourceOverride)> {
        parent_targets
            .get(idx)
            .and_then(Option::as_ref)
            .map(|t| (t.ref_hash, t.source_override.clone()))
    };
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for &idx in active_members {
        let res = prepared[idx].cargo_chain().residues.as_slice();
        let pk = parent_key(idx);
        if let Some((_, members)) = groups.iter_mut().find(|(rep, _)| {
            prepared[*rep].cargo_chain().residues.as_slice() == res && parent_key(*rep) == pk
        }) {
            members.push(idx);
        } else {
            groups.push((idx, vec![idx]));
        }
    }
    groups
}

/// Deterministic quality rank key for experimental `.p3d` chains inside [`ResolvedTemplateCatalog`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CatalogExpChainRank {
    inv_in_assembly1: core::cmp::Reverse<bool>,
    inv_span_len: core::cmp::Reverse<u16>,
    resolution_nulls_last: u16,
    chain_id: u32,
}

pub(super) fn extract_solved_promotion_targets(
    asm_input: &AssemblyInterfaceMaskInput<'_>,
) -> Vec<Option<SolvedTemplatePromotionTarget>> {
    let n = asm_input.prepared.len();
    let mut targets = vec![None; n];
    let Some(top_asm) = asm_input.shared_pdb_assemblies.first() else {
        return targets;
    };
    let valid_chains = asm_input
        .prepared
        .iter()
        .filter(|p| p.is_valid_protein())
        .count();
    let eligible = match asm_input.novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            valid_chains < 2 || top_asm.subunit_mappings.len() >= 2
        }
        // INV-W15A-EXACT-100-SOLVED-3: preserve Phase-C full-length (`>= 80%` bidirectional cov,
        // `95..=99%` ID) experimental monomer template promotion over partial fragments without
        // elevating `novelty_status` to `AlreadySolved` or widening multimer co-complex promotion.
        ConstructNoveltyStatus::HomologTemplateKnown if valid_chains == 1 => {
            top_asm.subunit_mappings.len() == 1
                && top_asm.subunit_mappings.first().is_some_and(|m| {
                    crate::solved_tier::MonomerFullCoverageTier::classify_experimental(
                        crate::solved_tier::TemplateCoverageMetrics::new(
                            m.pct_id_1d,
                            m.cov_query,
                            m.cov_target,
                        ),
                    )
                    .is_full_coverage_high_id()
                })
        }
        _ => false,
    };
    if !eligible {
        return targets;
    }
    let Some(pdb_id) = parse_pdb_id_4_upper(&top_asm.pdb_id) else {
        return targets;
    };
    for mapping in &top_asm.subunit_mappings {
        let Some(q_idx) = mapping
            .query_chain_id
            .checked_sub(1)
            .and_then(|v| usize::try_from(v).ok())
        else {
            continue;
        };
        if q_idx >= n {
            continue;
        }
        if let Some(&resolved) = asm_input
            .resolved_assembly_chains
            .get(&(top_asm.pdb_id.clone(), mapping.pdb_chain.clone()))
        {
            targets[q_idx] = Some(SolvedTemplatePromotionTarget {
                source_cid: resolved.source_cid,
                pdb_id,
            });
        }
    }
    targets
}

/// Pools all unique Stage-5 solved promotion candidates mapped to any member of a
/// `cargo_partition` equivalence class in deterministic ascending `P3dChainId` order so homomer
/// ASU density asymmetries and differently-tagged same-cargo copies remain strictly
/// permutation-invariant (`INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-SEAM-5`).
pub(super) fn pool_class_solved_targets(
    member_indices: &[usize],
    per_chain_targets: &[Option<SolvedTemplatePromotionTarget>],
) -> Vec<SolvedTemplatePromotionTarget> {
    let mut pooled: Vec<SolvedTemplatePromotionTarget> = member_indices
        .iter()
        .filter_map(|&idx| per_chain_targets.get(idx).copied().flatten())
        .collect();
    pooled.sort_unstable_by_key(|t| t.source_cid);
    pooled.dedup_by_key(|t| t.source_cid);
    pooled
}

pub(super) fn seed_phase_c_p3d_cache(
    template_catalog: Option<&ResolvedTemplateCatalog>,
) -> BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>> {
    let mut cache = BTreeMap::new();
    let Some(cat) = template_catalog else {
        return cache;
    };
    for entry in cat.entries.iter().flatten() {
        if let Some(arc) = entry.dual_track.primary_3d.as_ref()
            && !arc.is_subrange_sliced()
            && let Some(cid) = arc.p3d_chain_id()
        {
            cache
                .entry(cid)
                .or_insert_with(|| std::sync::Arc::clone(arc));
        }
    }
    cache
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn collect_catalog_experimental_cids(
        self,
        cargo_residues: &[Residue],
        target_cid: Option<ClusterId>,
        exact_member_anchor: Option<ExactMemberAnchor>,
        primary_exp_cid: Option<P3dChainId>,
    ) -> Vec<P3dChainId> {
        let Some(p3d) = self.structure_vault() else {
            return primary_exp_cid.into_iter().collect();
        };
        if is_low_complexity_sequence(cargo_residues) {
            return Vec::new();
        }
        let view = p3d.index_view();
        let mut ranked: Vec<(CatalogExpChainRank, P3dChainId)> = Vec::new();
        let mut push_if_exp = |cid: P3dChainId| {
            if Some(cid) == primary_exp_cid {
                return;
            }
            let Some(q) = P3dExpChainQuality::from_view(&view, cid) else {
                return;
            };
            ranked.push((
                CatalogExpChainRank {
                    inv_in_assembly1: core::cmp::Reverse(q.in_assembly1),
                    inv_span_len: core::cmp::Reverse(q.span_len),
                    resolution_nulls_last: q.resolution_nulls_last,
                    chain_id: cid.get(),
                },
                cid,
            ));
        };

        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
            cargo_residues,
        ))) {
            push_if_exp(cid);
        }
        self.for_each_p3d_join_entry_for_anchor(exact_member_anchor, target_cid, |e| {
            push_if_exp(e.chain_id);
        });
        ranked.sort_unstable_by_key(|&(rank, cid)| (cid.get(), rank));
        ranked.dedup_by_key(|(_, cid)| *cid);
        ranked.sort_unstable_by_key(|&(rank, _)| rank);

        let packed_table = p3d.packed_residue_table();
        let mut out = Vec::with_capacity(MAX_CATALOG_EXP_CIDS_PER_CHAIN);
        if let Some(prim) = primary_exp_cid
            && !is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), prim)
        {
            out.push(prim);
        }
        for (_, cid) in ranked {
            if out.len() >= MAX_CATALOG_EXP_CIDS_PER_CHAIN {
                break;
            }
            if !is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cid) {
                out.push(cid);
            }
        }
        out
    }

    fn collect_pooled_class_pinned_exp_cids(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        members: &[usize],
        prepared: &[PreparedChainState],
        cargo_residues: &[Residue],
    ) -> Vec<P3dChainId> {
        let packed_table = p3d.packed_residue_table();
        let mut pooled: Vec<P3dChainId> = Vec::new();
        for &m in members {
            let (pin, tok_opt) = HeaderTemplatePin::classify(&prepared[m].cargo_chain().header);
            if pin != HeaderTemplatePin::ExplicitChainOrPdb {
                continue;
            }
            let Some(tok) = tok_opt else {
                continue;
            };
            let Some(cid) = p3d.resolve_primary_chain_id_for_selector(tok) else {
                continue;
            };
            if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if loaded
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
                && !is_unmodeled_or_low_complexity_p3d_template(&loaded)
                && VaultService::<S>::precomputed_3d_matches_construct_homology(
                    &loaded,
                    cargo_residues,
                )
            {
                pooled.push(cid);
            }
        }
        pooled.sort_unstable_by_key(|c| c.get());
        pooled.dedup();
        pooled
    }

    fn resolve_parent_anchored_dual_track(
        self,
        spec: &FreshCatalogEntrySpec<'_>,
        pt: &ParentAnchoredTemplateTarget,
    ) -> ResolvedDualTrackTemplates {
        let mut dual_track = match &pt.source_override {
            ParentTemplateSourceOverride::DirectP3dChain(cid) => {
                let primary_3d = self
                    .load_p3d_chain_as_precomputed(*cid)
                    .filter(|p| !is_unmodeled_or_low_complexity_p3d_template(p))
                    .map(std::sync::Arc::new);
                ResolvedDualTrackTemplates {
                    primary_3d,
                    afdb_disorder_track: None,
                }
            }
            ParentTemplateSourceOverride::DirectInlineStructure(p3d) => {
                ResolvedDualTrackTemplates {
                    primary_3d: Some(std::sync::Arc::clone(p3d)),
                    afdb_disorder_track: None,
                }
            }
            ParentTemplateSourceOverride::VaultAnchored {
                target_cid: pt_cid,
                exact_anchor: pt_anchor,
            } => {
                let parent_hits = self.structure_vault().map_or_default(|p3d| {
                    self.resolve_audit_p3d_novelty_hits(
                        p3d,
                        &pt.ref_chain.header,
                        &pt.ref_chain.residues,
                        spec.primary_cluster_hits,
                        false,
                    )
                });
                self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                    header: &pt.ref_chain.header,
                    construct_slice: pt.ref_chain.as_polypeptide_slice(),
                    sp_override: SignalPeptideOverride::Predicted,
                    leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe::None,
                    target_cid: (*pt_cid).or(spec.target_cid),
                    exact_member_anchor: (*pt_anchor).or(spec.exact_anchor),
                    structural_hits: &parent_hits,
                    monomer_pref: spec.monomer_pref,
                })
            }
        };
        // INV-W14B-PARENT-3D-ANCHOR-SSOT-1: re-project auxiliary AFDB disorder track onto
        // `cargo_chain.residues` so all `AtomConstructProjection` arrays match `eval_chain.len()`
        // even when `cargo_chain` contains an indel relative to `parent_ref_chain`.
        if let Some(ref mut track) = dual_track.afdb_disorder_track {
            track.projection =
                AtomConstructProjection::<Construct>::build(&track.p3d, &spec.cargo_chain.residues);
        }
        dual_track
    }

    fn build_fresh_catalog_entry(
        self,
        spec: &FreshCatalogEntrySpec<'_>,
    ) -> ResolvedChainTemplateEntry {
        let is_parent_anchored_3d = spec.parent_target.is_some();
        let dual_track = if let Some(pt) = spec.parent_target {
            self.resolve_parent_anchored_dual_track(spec, pt)
        } else {
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: spec.header_override.unwrap_or(&spec.cargo_chain.header),
                construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                sp_override: SignalPeptideOverride::Predicted,
                leading_trim: spec.leading_trim,
                target_cid: spec.target_cid,
                exact_member_anchor: spec.exact_anchor,
                structural_hits: spec.structural_hits,
                monomer_pref: spec.monomer_pref,
            })
        };
        let primary_exp_cid = dual_track
            .primary_3d
            .as_deref()
            .filter(|p| {
                p.resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental)
            })
            .and_then(PrecomputedCluster3d::p3d_chain_id);
        let experimental_cids = if let Some(prim) = primary_exp_cid
            && (spec.is_monomer
                || (spec.multimer_has_shared_exact
                    && spec
                        .structural_hits
                        .iter()
                        .any(|h| h.chain_id == prim.get())))
        {
            vec![prim]
        } else if spec.is_monomer
            && self.structure_vault().is_some_and(|p3d| {
                let packed_table = p3d.packed_residue_table();
                spec.structural_hits.iter().any(|h| {
                    crate::multimer::is_solved_experimental_hit(p3d, packed_table.as_ref(), h)
                })
            })
        {
            Vec::new()
        } else if !spec.is_monomer && spec.multimer_has_shared_exact {
            primary_exp_cid.into_iter().collect()
        } else {
            self.collect_catalog_experimental_cids(
                &spec.cargo_chain.residues,
                spec.target_cid,
                spec.exact_anchor,
                primary_exp_cid,
            )
        };
        ResolvedChainTemplateEntry {
            dual_track,
            primary_exp_cid,
            experimental_cids,
            is_parent_anchored_3d,
        }
    }

    fn append_pooled_pinned_cids(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        active_members: &[usize],
        prepared: &[PreparedChainState],
        cargo_residues: &[Residue],
        dest: &mut Vec<P3dChainId>,
    ) {
        let pooled = self.collect_pooled_class_pinned_exp_cids(
            p3d,
            active_members,
            prepared,
            cargo_residues,
        );
        for cid in pooled {
            if dest.len() >= MAX_CATALOG_EXP_CIDS_PER_CHAIN {
                break;
            }
            if !dest.contains(&cid) {
                dest.push(cid);
            }
        }
    }

    fn resolve_inline_only_template_catalog(
        n: usize,
        parent_anchored_targets: &[Option<ParentAnchoredTemplateTarget>],
    ) -> ResolvedTemplateCatalog {
        let mut entries: Vec<Option<ResolvedChainTemplateEntry>> = (0..n).map(|_| None).collect();
        for (idx, pt_opt) in parent_anchored_targets.iter().enumerate() {
            if idx < n
                && let Some(pt) = pt_opt.as_ref()
                && let ParentTemplateSourceOverride::DirectInlineStructure(inline_p3d) =
                    &pt.source_override
            {
                entries[idx] = Some(ResolvedChainTemplateEntry {
                    dual_track: ResolvedDualTrackTemplates {
                        primary_3d: Some(std::sync::Arc::clone(inline_p3d)),
                        afdb_disorder_track: None,
                    },
                    primary_exp_cid: None,
                    experimental_cids: Vec::new(),
                    is_parent_anchored_3d: true,
                });
            }
        }
        ResolvedTemplateCatalog { entries }
    }

    /// Resolves per-chain primary/disorder 3D templates and bounded experimental `.p3d` candidate
    /// lists once per `cargo_partition` equivalence class (Phase A, `INV-W4C-TEMPLATE-CATALOG-3`,
    /// `INV-W4C-CARGO-NORM-1`, `INV-SEAM-5`), resolving multi-copy classes header-agnostically
    /// while pooling explicit pinned PDB hints across all members and separating cargo-invariant
    /// `cargo_sp_override` from per-chain eval-frame `(eval_sp_override, eval_curated_stored_tm)`.
    pub(crate) fn resolve_chain_template_catalog(
        self,
        input: &TemplateCatalogBuildInput<'_>,
    ) -> ResolvedTemplateCatalog {
        let n = input.prepared.len();
        let Some(p3d) = self.structure_vault() else {
            return Self::resolve_inline_only_template_catalog(n, input.parent_anchored_targets);
        };
        let mut entries: Vec<Option<ResolvedChainTemplateEntry>> = (0..n).map(|_| None).collect();
        if n == 0 {
            return ResolvedTemplateCatalog { entries };
        }
        let is_monomer = n == 1;
        // Acyclic Phase A (`INV-W9-TEMPLATE-RANK-ISOLATION-6`): ALWAYS resolve each chain's
        // independent `primary_3d` with `PreferSameSpeciesOrMonomer` so unrelated chains in
        // multimers (e.g. `Lysozyme:p53`) preserve exact standalone monomer invariance (`5MCT_A`),
        // while `experimental_cids` collection stays partner-species-neutral for Stage 5.
        let monomer_pref = MonomerAssemblyPreference::PreferSameSpeciesOrMonomer;
        let multimer_has_shared_exact = n > 1
            && crate::multimer::multimer_hits_already_have_exact_shared_stem(
                p3d,
                input.prepared,
                input.cargo_chains,
                input.per_chain_hits,
            );

        for class in input.cargo_partition.classes() {
            let active_members: Vec<usize> = class
                .member_indices
                .iter()
                .copied()
                .filter(|&m| input.prepared[m].is_full_protein())
                .collect();
            if active_members.is_empty() {
                continue;
            }
            let is_multi_copy = class.is_multi_copy();
            for (sub_rep_idx, sub_members) in group_indices_by_cargo_and_parent(
                &active_members,
                input.prepared,
                input.parent_anchored_targets,
            ) {
                let Some(rep_valid) = input.prepared[sub_rep_idx].as_full_protein() else {
                    continue;
                };
                let pinned_cid = input
                    .cluster_pin
                    .for_chain(sub_rep_idx, is_monomer)
                    .cluster_id();
                let target_cid = pinned_cid.or_else(|| {
                    input
                        .primary_clusters
                        .hits_for_chain(sub_rep_idx)
                        .first()
                        .map(|h| h.cluster_id)
                });
                let rep_anchor = input
                    .exact_member_anchors
                    .get(sub_rep_idx)
                    .copied()
                    .flatten();
                let all_scar = sub_members.iter().all(|&m| {
                    input.prepared[m]
                        .as_full_protein()
                        .is_some_and(|v| v.n_p1_prime_scar.is_present())
                });
                let leading_trim = if all_scar {
                    pvault_query::service::colabfold::NeoNTermTrimProbe::TrimLeading1Aa
                } else {
                    pvault_query::service::colabfold::NeoNTermTrimProbe::None
                };
                let parent_target = input
                    .parent_anchored_targets
                    .get(sub_rep_idx)
                    .and_then(Option::as_ref);
                let mut rep_entry = self.build_fresh_catalog_entry(&FreshCatalogEntrySpec {
                    cargo_chain: &rep_valid.cargo_chain,
                    leading_trim,
                    header_override: is_multi_copy.then_some(""),
                    target_cid,
                    exact_anchor: rep_anchor,
                    primary_cluster_hits: input.primary_clusters.hits_for_chain(sub_rep_idx),
                    structural_hits: input.per_chain_hits.hits_for_chain(sub_rep_idx),
                    parent_target,
                    is_monomer,
                    monomer_pref,
                    multimer_has_shared_exact,
                });
                if is_multi_copy {
                    self.append_pooled_pinned_cids(
                        p3d,
                        &active_members,
                        input.prepared,
                        &rep_valid.cargo_chain.residues,
                        &mut rep_entry.experimental_cids,
                    );
                }
                for &m in sub_members.iter().skip(1) {
                    entries[m] = Some(ResolvedChainTemplateEntry {
                        dual_track: rep_entry.dual_track.clone(),
                        primary_exp_cid: rep_entry.primary_exp_cid,
                        experimental_cids: rep_entry.experimental_cids.clone(),
                        is_parent_anchored_3d: rep_entry.is_parent_anchored_3d,
                    });
                }
                entries[sub_rep_idx] = Some(rep_entry);
            }
        }
        ResolvedTemplateCatalog { entries }
    }

    pub(super) fn load_cached_valid_p3d_arc(
        self,
        cid: P3dChainId,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<std::sync::Arc<PrecomputedCluster3d>> {
        if let Some(cached) = p3d_cache.get(&cid) {
            return (!is_unmodeled_or_low_complexity_p3d_template(cached))
                .then(|| std::sync::Arc::clone(cached));
        }
        if self
            .structure_vault()
            .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid))
        {
            return None;
        }
        let loaded = self.load_p3d_chain_as_precomputed(cid)?;
        if is_unmodeled_or_low_complexity_p3d_template(&loaded) {
            return None;
        }
        let arc = std::sync::Arc::new(loaded);
        p3d_cache.insert(cid, std::sync::Arc::clone(&arc));
        Some(arc)
    }

    fn select_best_solved_promotion_candidate(
        self,
        targets: &[SolvedTemplatePromotionTarget],
        cargo_residues: &[Residue],
        sp_cleavage_pos: usize,
        monomer_pref: MonomerAssemblyPreference,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<BestSolvedPromotionCandidate> {
        let policy = self.template_ranking_policy(monomer_pref);
        let p3d_view = self.structure_vault().map(|p| p.index_view());
        let mut best: Option<BestSolvedPromotionCandidate> = None;
        for &target in targets {
            let Some(arc) = self.load_cached_valid_p3d_arc(target.source_cid, p3d_cache) else {
                continue;
            };
            if !arc
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            let proj = AtomConstructProjection::<Construct>::build(&arc, cargo_residues);
            let cov = proj.projected_identity_and_coverage(
                arc.active_3d_residues(),
                cargo_residues,
                sp_cleavage_pos,
            );
            if !cov.meets_construct_homology(cargo_residues.len()) {
                continue;
            }
            let eff_cov = cov.effective_cov_pct(true);
            let cov_target_pct = exact_target_cov_pct(cov.aligned_pairs, arc.unsliced_atom_len());
            let aligned_aa = u16::try_from(cov.aligned_pairs).unwrap_or(u16::MAX);
            let pct_id_1d = cov.pct_id_1d;
            let base_key = TemplateRankKey::from_precomputed_3d(
                &arc,
                pct_id_1d,
                aligned_aa,
                eff_cov,
                cov_target_pct,
            );
            let rank_key = match p3d_view.as_ref() {
                Some(view) => {
                    base_key.with_optional_ranking_policy_in_view(target.source_cid, view, policy)
                }
                None => base_key.with_optional_ranking_policy(target.source_cid, policy),
            };
            if best.as_ref().is_none_or(|b| rank_key < b.rank_key) {
                best = Some(BestSolvedPromotionCandidate {
                    target,
                    arc,
                    eff_cov,
                    pct_id_1d,
                    rank_key,
                });
            }
        }
        best
    }

    /// Reconciles Phase A's independently ranked `primary_3d` against the class-pooled Stage-5
    /// `AlreadySolved` assembly/monomer candidates (and `NovelComplex` per-chain solved fallbacks)
    /// BEFORE NeRF-decoding surface, disulfides, and holo cofactors (`INV-PR1-TEMPLATE-AUTHORITY-1`,
    /// `INV-SEAM-PIN-2`, `INV-SEAM-NOVELCOMPLEX-SOLVED-3`). Preserves explicit user `--cluster-id`
    /// (`ClusterPin::UserExplicit`), explicit FASTA header pins (`AF-*`, `XXXX_Y`, `chain_<id>`),
    /// and AFDB dual-track disorder handling, while allowing `ClusterPin::AutoSeededForSuite` to
    /// reconcile cleanly without `COH-SOLVED-PDB-DRIFT-1`.
    pub(super) fn reconcile_solved_primary_template(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        resolved: &mut ResolvedDualTrackTemplates,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) {
        let is_own_cluster_pin = spec
            .exact_member_anchor
            .is_some_and(|a| a.scope == crate::ExactAnchorClusterScope::InPrimaryCluster);
        if spec.solved_targets.is_empty()
            || (spec.cluster_pin.is_user_explicit() && !is_own_cluster_pin)
        {
            return;
        }
        if !spec.header_agnostic
            && HeaderTemplatePin::classify(&spec.cargo_chain.header).0
                != HeaderTemplatePin::Unpinned
        {
            return;
        }
        let cargo_residues = spec.cargo_chain.residues.as_slice();
        let sp_cleavage_pos = resolve_cassette_aware_sp_cleavage_pos(
            spec.cargo_chain.as_polypeptide_slice(),
            SignalPeptideOverride::Predicted,
        );
        let Some(best) = self.select_best_solved_promotion_candidate(
            spec.solved_targets,
            cargo_residues,
            sp_cleavage_pos,
            spec.monomer_pref,
            p3d_cache,
        ) else {
            return;
        };
        if resolved.primary_3d.as_deref().is_some_and(|inc| {
            !inc.is_subrange_sliced() && inc.p3d_chain_id() == Some(best.target.source_cid)
        }) {
            return;
        }
        if !self.should_promote_solved_template(
            spec.monomer_pref,
            resolved.primary_3d.as_deref(),
            cargo_residues,
            sp_cleavage_pos,
            &best,
        ) {
            return;
        }
        let prev = resolved.primary_3d.replace(best.arc);
        if let Some(new_primary) = resolved.primary_3d.as_deref() {
            let cache_hint = if let Some(track) = resolved.afdb_disorder_track.take() {
                AuxiliaryAfdbCacheHint::ValidatedTrack(track)
            } else if let Some(displaced) = prev.filter(|p| {
                !p.resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental)
            }) {
                AuxiliaryAfdbCacheHint::UnvalidatedPredicted(displaced)
            } else {
                AuxiliaryAfdbCacheHint::None
            };
            let aux_spec = AuxiliaryAfdbReconcileSpec {
                construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                sp_override: SignalPeptideOverride::Predicted,
                sp_cleavage_pos,
                target_cid: spec.target_cid,
                exact_member_sid: spec.exact_member_anchor.map(|a| a.seq_id),
                structural_hits: spec.structural_hits,
            };
            resolved.afdb_disorder_track =
                self.reconcile_auxiliary_afdb_track(new_primary, &aux_spec, cache_hint);
        }
    }

    fn should_promote_solved_template(
        self,
        monomer_pref: MonomerAssemblyPreference,
        incumbent: Option<&PrecomputedCluster3d>,
        cargo_residues: &[Residue],
        sp_cleavage_pos: usize,
        best: &BestSolvedPromotionCandidate,
    ) -> bool {
        let Some(inc) = incumbent else {
            return true;
        };
        let inc_proj = AtomConstructProjection::<Construct>::build(inc, cargo_residues);
        let inc_cov = inc_proj.projected_identity_and_coverage(
            inc.active_3d_residues(),
            cargo_residues,
            sp_cleavage_pos,
        );
        let inc_is_exp = inc
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental);
        let inc_eff_cov = inc_cov.effective_cov_pct(inc_is_exp);
        let inc_cov_target_pct =
            exact_target_cov_pct(inc_cov.aligned_pairs, inc.unsliced_atom_len());
        let inc_aligned_aa = u16::try_from(inc_cov.aligned_pairs).unwrap_or(u16::MAX);
        let policy = self.template_ranking_policy(monomer_pref);
        let p3d_view = self.structure_vault().map(|p| p.index_view());
        let inc_cid = inc.p3d_chain_id();
        let inc_base = TemplateRankKey::from_precomputed_3d(
            inc,
            inc_cov.pct_id_1d,
            inc_aligned_aa,
            inc_eff_cov,
            inc_cov_target_pct,
        );
        let inc_key = match (inc_cid, p3d_view.as_ref()) {
            (Some(cid), Some(view)) => {
                inc_base.with_optional_ranking_policy_in_view(cid, view, policy)
            }
            (Some(cid), None) => inc_base.with_optional_ranking_policy(cid, policy),
            (None, _) => inc_base,
        };
        if !inc_is_exp {
            let solved_tier = (
                best.rank_key.authority.pre_species.identity_tier,
                best.rank_key.authority.pre_species.coverage_tier,
                best.rank_key.authority.pre_species.accuracy_tier,
            );
            let inc_tier = (
                inc_key.authority.pre_species.identity_tier,
                inc_key.authority.pre_species.coverage_tier,
                inc_key.authority.pre_species.accuracy_tier,
            );
            return solved_tier <= inc_tier;
        }
        // `P1-5` (`INV-W6-NOVELTY-SSOT-3`, `INV-W9-SOLVED-TIER-BIDIR-4`,
        // `INV-W15A-EXACT-100-SOLVED-3`): when Stage-5 identifies a full-length high-identity
        // experimental monomer (`eff_cov >= 80% && pct_id >= 95%`, non-worse partner species
        // class, e.g. α-synuclein `1XQ8_A` at 100% cov or a `95–99%`-ID point mutant) against a
        // partial-coverage incumbent (`< 80%`, e.g. `9CK3_A` fibril core at 50% cov), promote the
        // full-length experimental structure while keeping `AlreadySolved` strictly at exact 100%.
        let full_solved_replaces_partial_monomer = monomer_pref
            == MonomerAssemblyPreference::PreferSameSpeciesOrMonomer
            && best.eff_cov >= crate::solved_tier::SolvedTemplateTier::MIN_COV_QUERY_PCT
            && best.pct_id_1d
                >= crate::solved_tier::MonomerFullCoverageTier::HIGH_ID_FULL_COVERAGE_MIN_PCT_ID
            && inc_eff_cov < crate::solved_tier::SolvedTemplateTier::MIN_COV_QUERY_PCT
            && best.eff_cov >= inc_eff_cov.saturating_add(25)
            && best.rank_key.authority.partner_species_class
                <= inc_key.authority.partner_species_class;
        if full_solved_replaces_partial_monomer {
            true
        } else if monomer_pref == MonomerAssemblyPreference::PreferSameSpeciesOrMonomer
            && best.rank_key.monomer_authority_tier() > inc_key.monomer_authority_tier()
        {
            false
        } else if precomputed_template_matches_pdb_id(inc, best.target.pdb_id_str()) {
            best.eff_cov > inc_eff_cov
        } else {
            best.eff_cov
                .saturating_add(SOLVED_TEMPLATE_PROMOTION_COV_TOLERANCE_PCT)
                >= inc_eff_cov
        }
    }
}
