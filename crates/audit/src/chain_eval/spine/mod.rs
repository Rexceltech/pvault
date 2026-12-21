//! Precomputed Per-Chain 3D Spines, Guarded Quaternary Interface Masks, and Homolog TM Refutation.

mod catalog;
mod interfaces;
pub(crate) mod templates;
mod tm_3d_bayes;
mod tm_homolog;
mod tm_slab;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpineClassKey {
    pub(crate) chain_kind: EvaluatedChainKind,
    pub(crate) cassette_strip_kind: CassetteStripKind,
    pub(crate) cargo_offset_in_eval: u16,
    pub(crate) target_cid: Option<ClusterId>,
    pub(crate) parent_ref_hash: Option<pvault_core::types::SeqHash64>,
    pub(crate) direct_inline_p3d_addr: Option<usize>,
}

fn build_spine_class_key(
    asm_input: &AssemblyInterfaceMaskInput<'_>,
    idx: usize,
    chain_kind: EvaluatedChainKind,
    valid: &crate::ValidPreparedChain,
    target_cid: Option<ClusterId>,
) -> SpineClassKey {
    let parent_target = asm_input
        .parent_anchored_targets
        .get(idx)
        .and_then(Option::as_ref);
    let parent_ref_hash = parent_target.map(|t| t.ref_hash);
    let direct_inline_p3d_addr = parent_target.and_then(|t| match &t.source_override {
        super::frames::ParentTemplateSourceOverride::DirectInlineStructure(p3d) => {
            Some(std::sync::Arc::as_ptr(p3d).addr())
        }
        super::frames::ParentTemplateSourceOverride::DirectP3dChain(_)
        | super::frames::ParentTemplateSourceOverride::VaultAnchored { .. } => None,
    });
    SpineClassKey {
        chain_kind,
        cassette_strip_kind: valid.cassette_strip_kind,
        cargo_offset_in_eval: valid.cargo_offset_in_eval,
        target_cid,
        parent_ref_hash,
        direct_inline_p3d_addr,
    }
}

/// Output of [`crate::AuditSvc::precompute_chain_spines`] bundling per-chain 3D spines with the
/// canonical sorted, deduplicated undirected `(lo, hi)` covalent inter-chain 3D disulfide edges in
/// full `0..prepared.len()` chain-index space.
pub(crate) struct PrecomputedChainSpines {
    pub(crate) spines: Vec<PrecomputedChainSpine>,
    pub(crate) covalent_disulfide_edges: Vec<(usize, usize)>,
}

pub(crate) use self::interfaces::AssemblyInterfaceMaskInput;
#[cfg(test)]
pub(crate) use self::interfaces::order_shared_assemblies_for_interface_projection;
#[cfg(test)]
pub(crate) use self::templates::{
    AuxiliaryAfdbCacheHint, AuxiliaryAfdbReconcileSpec, HeaderTemplatePin,
};
pub(super) use self::tm_3d_bayes::{
    ChainLoopSidednessInput, evaluate_chain_tm_loop_sidedness_posteriors,
    evaluate_strongest_pvtopo_tm_helix_posterior, evaluate_strongest_retained_tm_helix_posterior,
};
pub(crate) use self::tm_3d_bayes::{
    StandaloneProjected3dTrack, Tm3dChainEvalCache, TmSpan3dEnvironment,
    evaluate_standalone_span_envs, tm_helix_posterior_passes_admission,
};
#[cfg(test)]
pub(crate) use self::tm_3d_bayes::{
    apply_3d_tm_corroboration_and_globular_filter, classify_tm_helix_3d_slab_evidence,
    resolve_tm_insertion_context,
};
pub(super) use self::tm_homolog::InitialTopologyTmSpec;
pub use self::tm_slab::span_contradicted_by_beta_barrel_spans;
pub(crate) use self::tm_slab::{DualTrackMembraneSlabs3d, Tm3dTemplateTrack};
#[cfg(test)]
pub(crate) use self::tm_slab::{Tm3dCorroborationOutcome, corroborate_tm_spans_with_cached_slabs};

use self::catalog::{
    SolvedTemplatePromotionTarget, extract_solved_promotion_targets, pool_class_solved_targets,
    seed_phase_c_p3d_cache,
};
use self::interfaces::{
    mark_pairwise_interchain_3d_interfaces, propagate_homotypic_partial_template_masks,
};
use super::frames::{CassetteStripKind, ResolvedChainTemplateEntry};
use super::holo_propagate::ValidatedHoloCofactorResult;
use super::motifs::{
    filter_biophysically_impossible_sp_motifs, scan_sequence_motifs_with_projected_3di,
};
use super::{EvaluatedChainKind, PrecomputedChainSpine};
use crate::ExactMemberAnchor;
use crate::surface_and_rescue::{
    DualTrackTemplateResolveSpec, PrecomputedChainSpineCore, ResolvedDualTrackTemplates,
    SpineCoreBuildSpec,
};
use pvault_core::biophysics::{SignalPeptideOverride, has_construct_signal_peptide};
use pvault_core::types::{ClusterId, FrameMask, P3dChainId};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::service::colabfold::ChainClusterHitCsr;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::collections::BTreeMap;

struct FreshChainSpineBuildSpec<'a> {
    expressed_chain: &'a ParsedFastaChain,
    eval_chain: &'a ParsedFastaChain,
    cargo_chain: &'a ParsedFastaChain,
    leading_trim: pvault_query::service::colabfold::NeoNTermTrimProbe,
    header_agnostic: bool,
    cargo_offset_in_eval: u16,
    chain_kind: EvaluatedChainKind,
    cluster_pin: crate::ClusterPin,
    target_cid: Option<ClusterId>,
    exact_member_anchor: Option<ExactMemberAnchor>,
    cluster_hits: &'a [pvault_query::reader::search::TransitiveClusterHit],
    pass1_reuse_provenance: crate::search_seed::Stage1Pass1ReuseProvenance,
    structural_hits: &'a [P3dStructuralSearchHitDto],
    catalog_entry: Option<&'a ResolvedChainTemplateEntry>,
    solved_targets: &'a [SolvedTemplatePromotionTarget],
    is_parent_anchored_3d: bool,
    optimistic_novelty_sp_stripped: bool,
    monomer_pref: pvault_query::service::structure3d::MonomerAssemblyPreference,
}

/// Computes post-Stage-5 per-chain [`MonomerAssemblyPreference`] (`INV-W9-TEMPLATE-RANK-ISOLATION-6`):
/// `Neutral` strictly when a chain in a `>= 2`-valid-chain multimer participates in a co-resolved
/// `>= 2`-chain `SharedAssembly`; `PreferSameSpeciesOrMonomer` otherwise (preserving exact
/// standalone monomer template invariance for unrelated chains in `NovelComplex` multimers).
#[inline]
fn find_reusable_spine_donor(
    class_built: &[(SpineClassKey, usize)],
    prepared: &[crate::PreparedChainState],
    key: SpineClassKey,
    valid: &crate::chain_eval::frames::ValidPreparedChain,
) -> Option<usize> {
    class_built
        .iter()
        .find(|&&(k, donor_idx)| {
            k == key
                && prepared[donor_idx].eval_chain().residues == valid.eval_chain.residues
                && prepared[donor_idx].expressed_chain().residues == valid.expressed_chain.residues
        })
        .map(|&(_, donor_idx)| donor_idx)
}

#[inline]
fn classify_pvtopo_precomputed_hits(
    provenance: crate::search_seed::Stage1Pass1ReuseProvenance,
    hits: &[pvault_query::reader::search::TransitiveClusterHit],
) -> pvault_query::service::PvTopoPrecomputedHits<'_> {
    if provenance == crate::search_seed::Stage1Pass1ReuseProvenance::PureFullQueryPass1 {
        pvault_query::service::PvTopoPrecomputedHits::AuthoritativeFullSearch(hits)
    } else if hits.is_empty() {
        pvault_query::service::PvTopoPrecomputedHits::Unsearched
    } else {
        pvault_query::service::PvTopoPrecomputedHits::ExactMemberSeedOnly(hits)
    }
}

#[inline]
fn monomer_pref_for_chain_post_stage5(
    asm_input: &AssemblyInterfaceMaskInput<'_>,
    chain_idx: usize,
) -> pvault_query::service::structure3d::MonomerAssemblyPreference {
    let valid_chains = asm_input
        .prepared
        .iter()
        .filter(|p| p.is_valid_protein())
        .count();
    if valid_chains < 2 {
        return pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer;
    }
    let chain_id_1based = u32::try_from(chain_idx.saturating_add(1)).unwrap_or(u32::MAX);
    let in_shared_multimer_asm = asm_input.shared_pdb_assemblies.iter().any(|asm| {
        asm.subunit_mappings.len() >= 2
            && asm
                .subunit_mappings
                .iter()
                .any(|m| m.query_chain_id == chain_id_1based)
    });
    if in_shared_multimer_asm {
        pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral
    } else {
        pvault_query::service::structure3d::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_spine_templates_and_sp(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> ResolvedDualTrackTemplates {
        if !spec.chain_kind.is_full_protein() {
            return ResolvedDualTrackTemplates::default();
        }
        let mut resolved = if let Some(entry) = spec.catalog_entry {
            entry.dual_track.clone()
        } else {
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: if spec.header_agnostic {
                    ""
                } else {
                    &spec.cargo_chain.header
                },
                construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                sp_override: SignalPeptideOverride::Predicted,
                leading_trim: spec.leading_trim,
                target_cid: spec.target_cid,
                exact_member_anchor: spec.exact_member_anchor,
                structural_hits: spec.structural_hits,
                monomer_pref: spec.monomer_pref,
            })
        };
        if let Some(arc) = resolved.primary_3d.as_ref()
            && !arc.is_subrange_sliced()
            && let Some(cid) = arc.p3d_chain_id()
        {
            p3d_cache
                .entry(cid)
                .or_insert_with(|| std::sync::Arc::clone(arc));
        }
        if !spec.is_parent_anchored_3d {
            self.reconcile_solved_primary_template(spec, &mut resolved, p3d_cache);
        }
        resolved
    }

    fn resolve_spine_holo_in_eval_frame(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        pvtopo: Option<&super::pvtopo::PvTopoSpineCache>,
    ) -> ValidatedHoloCofactorResult {
        let eval_len = spec.eval_chain.residues.len();
        if !spec.chain_kind.is_full_protein() {
            return ValidatedHoloCofactorResult::empty(eval_len);
        }
        let cargo_offset0 = usize::from(spec.cargo_offset_in_eval);
        let eval_sp_override = pvtopo.map_or(
            SignalPeptideOverride::Predicted,
            super::pvtopo::PvTopoSpineCache::sp_override,
        );
        let expressed_sp_override = pvtopo.map_or(
            SignalPeptideOverride::Predicted,
            super::pvtopo::PvTopoSpineCache::expressed_sp_override,
        );
        let cargo_has_sp =
            has_construct_signal_peptide(spec.eval_chain.as_polypeptide_slice(), eval_sp_override)
                || (spec.expressed_chain.residues != spec.eval_chain.residues
                    && has_construct_signal_peptide(
                        spec.expressed_chain.as_polypeptide_slice(),
                        expressed_sp_override,
                    ));
        let redox_ctx =
            super::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(cargo_has_sp);
        let holo = self.resolve_validated_chain_holo_cofactors(
            &spec.cargo_chain.residues,
            pre_resolved_3d,
            redox_ctx,
        );
        holo.into_eval_frame(cargo_offset0, eval_len)
    }

    fn build_fresh_chain_spine(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> PrecomputedChainSpine {
        let chain = spec.eval_chain;
        let eval_len = chain.residues.len();
        let cargo_offset0 = usize::from(spec.cargo_offset_in_eval);
        let resolved = self.resolve_spine_templates_and_sp(spec, p3d_cache);
        let needs_rebase = cargo_offset0 > 0 || spec.cargo_chain.residues.len() != eval_len;
        let afdb_disorder_track = resolved.afdb_disorder_track.map(|mut track| {
            if needs_rebase {
                track.projection = track
                    .projection
                    .rebase_into_eval_frame(cargo_offset0, eval_len);
            }
            track
        });
        let pvtopo = if spec.chain_kind.is_full_protein()
            && let Some(topo_model) = self.topo_model()
        {
            super::pvtopo::build_spine_pvtopo_cache(&super::pvtopo::SpinePvTopoBuildSpec {
                topo_model,
                reader: self.reader(),
                structure_vault: self.structure_vault().map(std::sync::Arc::as_ref),
                tax_view: self.active_taxonomy_view(),
                expressed_residues: &spec.expressed_chain.residues,
                eval_residues: &spec.eval_chain.residues,
                cargo_residues: &spec.cargo_chain.residues,
                cargo_offset_in_eval: spec.cargo_offset_in_eval,
                primary_cluster_id: spec.target_cid,
                exact_seq_id: spec.exact_member_anchor.map(|a| a.seq_id),
                precomputed_hits: classify_pvtopo_precomputed_hits(
                    spec.pass1_reuse_provenance,
                    spec.cluster_hits,
                ),
                universe_mask: self.universe_mask(),
                primary_3d: resolved.primary_3d.as_deref(),
                afdb_disorder_3d: afdb_disorder_track.as_ref().map(|t| t.p3d.as_ref()),
            })
        } else {
            None
        };
        let holo = self.resolve_spine_holo_in_eval_frame(
            spec,
            resolved.primary_3d.as_deref(),
            pvtopo.as_ref(),
        );

        let chain_slice = chain.as_polypeptide_slice();
        let sp_override = pvtopo.as_ref().map_or(
            SignalPeptideOverride::Predicted,
            super::pvtopo::PvTopoSpineCache::sp_override,
        );
        // INV-D2-DISULFIDE-METAL-PRECEDENCE-1 + INV-COF-SSOT-1 + INV-TOPO-SINGLE-PASS-SPINE-1:
        // pass validated direct-template Fe-S metal-Cys indices, metal-only vetted contacts, and
        // single-authority `PVTOPO01 v2` `NeuralPredicted` SP override BEFORE Step 2 executes.
        let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice: chain_slice,
            pre_resolved_3d: resolved.primary_3d.as_deref(),
            afdb_disorder_track,
            sp_override,
            direct_fes_cys_construct_indices: &holo.direct_fes_cys_construct_indices,
            vetted_primary_metal_atom_contacts: holo.vetted_primary_metal_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        let mut matched_motifs = scan_sequence_motifs_with_projected_3di(
            chain_slice,
            resolved.primary_3d.as_deref(),
            core.projection.as_ref(),
        );
        let has_active_sec_spi = pvtopo.as_ref().map_or(
            core.soluble_core_crop.signal_peptide_cleavage_pos.is_some(),
            |cache| cache.cleavage_end0.is_some(),
        );
        filter_biophysically_impossible_sp_motifs(&mut matched_motifs, has_active_sec_spi);
        PrecomputedChainSpine {
            matched_motifs,
            pre_resolved_3d: resolved.primary_3d,
            core,
            pvtopo,
            quaternary_interface_mask: FrameMask::falses(eval_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(eval_len),
            cofactor_pocket_mask: holo.cofactor_pocket_mask,
            vetted_cofactor_contacts: holo.vetted_construct_contacts,
            vetted_primary_metal_atom_contacts: holo.vetted_primary_metal_atom_contacts,
            direct_fes_cys_construct_indices: holo.direct_fes_cys_construct_indices,
            verified_3d_cofactors: holo.verified_cofactors,
            verified_3d_cofactor_spans: holo.verified_cofactor_spans,
            sibling_apo_corroboration: holo.sibling_apo_corroboration,
            exp_pdb_cofactor_census: holo.exp_pdb_cofactor_census,
            has_shared_3d_co_complex: false,
            is_parent_anchored_3d: spec.is_parent_anchored_3d,
            optimistic_novelty_sp_stripped: spec.optimistic_novelty_sp_stripped,
            monomer_pref: spec.monomer_pref,
        }
    }

    fn clone_reusable_chain_spine(
        rep: &PrecomputedChainSpine,
        eval_len: usize,
    ) -> PrecomputedChainSpine {
        let mut cloned = rep.clone();
        cloned.quaternary_interface_mask = FrameMask::falses(eval_len);
        cloned.interchain_3d_mask = FrameMask::falses(0);
        cloned.interchain_disulfide_mask = FrameMask::falses(eval_len);
        cloned.has_shared_3d_co_complex = false;
        cloned
    }

    fn finalize_spine_quaternary_and_coiled_coil_masks(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Vec<(usize, usize)> {
        let mut covalent_edges: Vec<(usize, usize)> = Vec::new();
        mark_pairwise_interchain_3d_interfaces(
            asm_input.prepared,
            spines,
            self.structure_vault().map(std::sync::Arc::as_ref),
            &mut covalent_edges,
        );
        let _ = self.mark_solved_assembly_interchain_3d_interfaces(
            asm_input,
            spines,
            p3d_cache,
            &mut covalent_edges,
        );
        propagate_homotypic_partial_template_masks(asm_input.prepared, asm_input.partition, spines);

        // Single-chain queries against a multi-chain uploaded/staged complex (Rules 1 & 3 in
        // `parent_input.rs`) carry sibling partner contacts on `inline_oligomer_context()`;
        // project `interface_mask` through `ModelAtom -> Construct` so `surface_audit` (`SAP-8Å`,
        // `protected_interface_residues_count`), `cys_metal_solver`, and rescue stay 100%
        // consistent with `PVVEP` (`INV-INLINE-SAMEFRAME-PAIRING-3`).
        if spines.len() == 1
            && let Some(sp) = spines.first_mut()
            && let Some(p3d) = sp.pre_resolved_3d.as_ref()
            && let Some(proj) = sp.core.projection.as_ref()
            && let Some(iface_mask) = p3d
                .inline_oligomer_context()
                .and_then(|ctx| ctx.interface_mask.as_deref())
            && iface_mask.len() == p3d.atoms0.len()
        {
            proj.project_atom_mask_to_construct(
                pvault_core::types::FrameMaskRef::<pvault_core::types::ModelAtom>::new(iface_mask),
                &mut sp.quaternary_interface_mask,
            );
        }

        for (sp, prep) in spines.iter_mut().zip(asm_input.prepared) {
            let Some((_, valid)) = prep.as_valid() else {
                continue;
            };
            sp.interchain_3d_mask
                .clone_from(&sp.quaternary_interface_mask);
            sp.core
                .soluble_core_crop
                .mark_canonical_coiled_coil_heptad_mask(
                    &valid.eval_chain.residues,
                    sp.quaternary_interface_mask.as_bool_mut_slice(),
                );
        }
        covalent_edges.sort_unstable();
        covalent_edges.dedup();
        covalent_edges
    }

    pub(crate) fn precompute_chain_spines(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        primary_clusters: &ChainClusterHitCsr,
        exact_member_anchors: &[Option<ExactMemberAnchor>],
        cluster_pin: crate::ClusterPin,
    ) -> PrecomputedChainSpines {
        let n = asm_input.prepared.len();
        let is_monomer = n == 1;
        let solved_targets = extract_solved_promotion_targets(asm_input);
        let mut p3d_cache = seed_phase_c_p3d_cache(asm_input.template_catalog);
        let mut spine_slots: Vec<Option<PrecomputedChainSpine>> = (0..n).map(|_| None).collect();

        for class in asm_input.partition.classes() {
            let class_solved_targets =
                pool_class_solved_targets(&class.member_indices, &solved_targets);
            let mut class_built: Vec<(SpineClassKey, usize)> = Vec::new();
            for &idx in &class.member_indices {
                let prep = &asm_input.prepared[idx];
                let Some((chain_kind, valid)) = prep.as_valid() else {
                    spine_slots[idx] = Some(PrecomputedChainSpine::empty_short_circuit(
                        prep.expressed_chain().residues.len(),
                    ));
                    continue;
                };
                let eval_len = valid.eval_chain.residues.len();
                let chain_pin = cluster_pin.for_chain(idx, is_monomer);
                let target_cid = chain_pin.cluster_id().or_else(|| {
                    primary_clusters
                        .hits_for_chain(idx)
                        .first()
                        .map(|h| h.cluster_id)
                });
                let key = build_spine_class_key(asm_input, idx, chain_kind, valid, target_cid);
                if let Some(donor_idx) =
                    find_reusable_spine_donor(&class_built, asm_input.prepared, key, valid)
                    && let Some(donor) = spine_slots[donor_idx].as_ref()
                {
                    spine_slots[idx] = Some(Self::clone_reusable_chain_spine(donor, eval_len));
                    continue;
                }
                let catalog_entry = asm_input
                    .template_catalog
                    .and_then(|cat| cat.entries.get(idx))
                    .and_then(Option::as_ref);
                let is_parent_anchored_3d = key.parent_ref_hash.is_some()
                    || catalog_entry.is_some_and(|e| e.is_parent_anchored_3d);
                let optimistic_novelty_sp_stripped = asm_input
                    .novelty_core_spans
                    .get(idx)
                    .copied()
                    .flatten()
                    .is_some();
                let leading_trim = if !class.is_multi_copy() && valid.n_p1_prime_scar.is_present() {
                    pvault_query::service::colabfold::NeoNTermTrimProbe::TrimLeading1Aa
                } else {
                    pvault_query::service::colabfold::NeoNTermTrimProbe::None
                };
                let pass1_prov = asm_input
                    .pass1_reuse_provenance
                    .get(idx)
                    .copied()
                    .unwrap_or(crate::search_seed::Stage1Pass1ReuseProvenance::Ineligible);
                let spine = self.build_fresh_chain_spine(
                    &FreshChainSpineBuildSpec {
                        expressed_chain: &valid.expressed_chain,
                        eval_chain: &valid.eval_chain,
                        cargo_chain: &valid.cargo_chain,
                        leading_trim,
                        header_agnostic: class.is_multi_copy(),
                        cargo_offset_in_eval: valid.cargo_offset_in_eval,
                        chain_kind,
                        cluster_pin: chain_pin,
                        target_cid,
                        exact_member_anchor: exact_member_anchors.get(idx).copied().flatten(),
                        cluster_hits: primary_clusters.hits_for_chain(idx),
                        pass1_reuse_provenance: pass1_prov,
                        structural_hits: asm_input.per_chain_hits.hits_for_chain(idx),
                        catalog_entry,
                        solved_targets: &class_solved_targets,
                        is_parent_anchored_3d,
                        optimistic_novelty_sp_stripped,
                        monomer_pref: monomer_pref_for_chain_post_stage5(asm_input, idx),
                    },
                    &mut p3d_cache,
                );
                spine_slots[idx] = Some(spine);
                class_built.push((key, idx));
            }
        }

        let mut spines = materialize_spine_slots(spine_slots, asm_input.prepared);
        let covalent_disulfide_edges = self.finalize_spine_quaternary_and_coiled_coil_masks(
            asm_input,
            &mut spines,
            &mut p3d_cache,
        );
        PrecomputedChainSpines {
            spines,
            covalent_disulfide_edges,
        }
    }
}

fn materialize_spine_slots(
    spine_slots: Vec<Option<PrecomputedChainSpine>>,
    prepared: &[crate::PreparedChainState],
) -> Vec<PrecomputedChainSpine> {
    spine_slots
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            s.unwrap_or_else(|| {
                PrecomputedChainSpine::empty_short_circuit(prepared[i].eval_chain().residues.len())
            })
        })
        .collect()
}
