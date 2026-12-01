//! Precomputed Per-Chain 3D Spines, Guarded Quaternary Interface Masks, and Homolog TM Refutation.

mod catalog;
mod crop_tm;
mod interfaces;
mod templates;
mod tm_3d_bayes;

pub(super) use self::crop_tm::InitialCropTmSpec;
pub(crate) use self::interfaces::AssemblyInterfaceMaskInput;
#[cfg(test)]
pub(crate) use self::templates::HeaderTemplatePin;
pub(super) use self::tm_3d_bayes::{
    ChainLoopSidednessInput, evaluate_chain_tm_loop_sidedness_posteriors,
    evaluate_strongest_retained_tm_helix_posterior,
};
#[cfg(test)]
pub(crate) use self::tm_3d_bayes::{
    Tm3dChainEvalCache, TmSpan3dEnvironment, apply_3d_tm_corroboration_and_globular_filter,
    classify_tm_helix_3d_slab_evidence,
};

use self::catalog::{
    SolvedTemplatePromotionTarget, extract_solved_promotion_targets, pool_class_solved_targets,
    seed_phase_c_p3d_cache,
};
use self::interfaces::{
    mark_pairwise_interchain_3d_interfaces, propagate_homotypic_partial_template_masks,
};
use self::templates::{filter_non_poly_unknown_holo_hits, precomputed_chain_id};
use super::frames::{
    CassetteStripKind, ResolvedChainTemplateEntry, expand_bool_mask_at_offset,
    shift_usize_indices_at_offset,
};
use super::motifs::scan_sequence_motifs_with_projected_3di;
use super::{EvaluatedChainKind, PrecomputedChainSpine};
use crate::ExactMemberAnchor;
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, PrecomputedChainSpineCore,
    SecondaryExperimentalRef, SpineCoreBuildSpec,
};
use pvault_core::biophysics::{SignalPeptideOverride, has_construct_signal_peptide};
use pvault_core::types::{ClusterId, Construct, FrameMask, P3dChainId};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::colabfold::ChainClusterHitCsr;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::collections::BTreeMap;

/// Cohesive eval-frame holo cofactor validation bundle produced by
/// `resolve_spine_holo_in_eval_frame` (`INV-COF-SSOT-1`).
struct SpineHoloEvalResult {
    cofactor_pocket_mask: FrameMask<Construct>,
    verified_3d_cofactors: Vec<pvault_core::types::CofactorCode>,
    verified_3d_cofactor_spans: Vec<super::holo_propagate::VerifiedHoloCofactor>,
    propagated_metal_cys_construct_indices: Vec<usize>,
    vetted_cofactor_contacts: super::holo_propagate::VettedCofactorContactsBuf,
    vetted_primary_atom_contacts: super::holo_propagate::VettedPrimaryAtomContactsBuf,
    direct_primary_verified_cofactors: Vec<pvault_core::types::CofactorCode>,
}

impl SpineHoloEvalResult {
    fn empty(eval_len: usize) -> Self {
        Self {
            cofactor_pocket_mask: FrameMask::falses(eval_len),
            verified_3d_cofactors: Vec::new(),
            verified_3d_cofactor_spans: Vec::new(),
            propagated_metal_cys_construct_indices: Vec::new(),
            vetted_cofactor_contacts: super::holo_propagate::VettedCofactorContactsBuf::empty(),
            vetted_primary_atom_contacts:
                super::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
            direct_primary_verified_cofactors: Vec::new(),
        }
    }
}

struct FreshChainSpineBuildSpec<'a> {
    eval_chain: &'a ParsedFastaChain,
    cargo_chain: &'a ParsedFastaChain,
    header_agnostic: bool,
    cargo_offset_in_eval: u16,
    cassette_strip_kind: CassetteStripKind,
    chain_kind: EvaluatedChainKind,
    cluster_pin: crate::ClusterPin,
    target_cid: Option<ClusterId>,
    top_cluster_hit: Option<&'a TransitiveClusterHit>,
    exact_member_anchor: Option<ExactMemberAnchor>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
    catalog_entry: Option<&'a ResolvedChainTemplateEntry>,
    solved_targets: &'a [SolvedTemplatePromotionTarget],
}

/// Cohesive cargo- and eval-frame template + signal-peptide resolution bundle returned by
/// `AuditSvc::resolve_spine_templates_and_sp`.
struct ResolvedSpineTemplatesAndSp {
    cargo_sp_override: SignalPeptideOverride,
    eval_sp_override: SignalPeptideOverride,
    eval_curated_stored_tm: Option<u8>,
    primary_3d: Option<std::sync::Arc<PrecomputedCluster3d>>,
    afdb_disorder_track: Option<AfdbDisorderTrack>,
    secondary_experimental_ref: Option<SecondaryExperimentalRef>,
}

impl Default for ResolvedSpineTemplatesAndSp {
    fn default() -> Self {
        Self {
            cargo_sp_override: SignalPeptideOverride::Predicted,
            eval_sp_override: SignalPeptideOverride::Predicted,
            eval_curated_stored_tm: None,
            primary_3d: None,
            afdb_disorder_track: None,
            secondary_experimental_ref: None,
        }
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_spine_templates_and_sp(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) -> ResolvedSpineTemplatesAndSp {
        if !spec.chain_kind.is_full_protein() {
            return ResolvedSpineTemplatesAndSp::default();
        }
        let mut resolved = if let Some(entry) = spec.catalog_entry {
            ResolvedSpineTemplatesAndSp {
                cargo_sp_override: entry.cargo_sp_override,
                eval_sp_override: entry.eval_sp_override,
                eval_curated_stored_tm: entry.eval_curated_stored_tm,
                primary_3d: entry.dual_track.primary_3d.clone(),
                afdb_disorder_track: entry.dual_track.afdb_disorder_track.clone(),
                secondary_experimental_ref: entry.dual_track.secondary_experimental_ref.clone(),
            }
        } else {
            let sp_res = self.resolve_cargo_and_eval_curated_sp_context(
                &spec.eval_chain.residues,
                &spec.cargo_chain.residues,
                spec.top_cluster_hit,
                spec.exact_member_anchor,
                spec.cassette_strip_kind,
            );
            let dual =
                self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                    header: if spec.header_agnostic {
                        ""
                    } else {
                        &spec.cargo_chain.header
                    },
                    construct_slice: spec.cargo_chain.as_polypeptide_slice(),
                    sp_override: sp_res.cargo_sp_override,
                    target_cid: spec.target_cid,
                    exact_member_anchor: spec.exact_member_anchor,
                    structural_hits: spec.structural_hits,
                });
            ResolvedSpineTemplatesAndSp {
                cargo_sp_override: sp_res.cargo_sp_override,
                eval_sp_override: sp_res.eval_sp_override,
                eval_curated_stored_tm: sp_res.eval_curated_stored_tm,
                primary_3d: dual.primary_3d,
                afdb_disorder_track: dual.afdb_disorder_track,
                secondary_experimental_ref: dual.secondary_experimental_ref,
            }
        };
        if let Some(arc) = resolved.primary_3d.as_ref() {
            p3d_cache
                .entry(precomputed_chain_id(arc))
                .or_insert_with(|| std::sync::Arc::clone(arc));
        }
        self.reconcile_solved_primary_template(spec, &mut resolved, p3d_cache);
        resolved
    }

    fn resolve_spine_holo_in_eval_frame(
        self,
        spec: &FreshChainSpineBuildSpec<'_>,
        cargo_sp_override: SignalPeptideOverride,
        eval_sp_override: SignalPeptideOverride,
        pre_resolved_3d: Option<&PrecomputedCluster3d>,
        afdb_p3d: Option<&PrecomputedCluster3d>,
    ) -> SpineHoloEvalResult {
        let eval_len = spec.eval_chain.residues.len();
        if !spec.chain_kind.is_full_protein() {
            return SpineHoloEvalResult::empty(eval_len);
        }
        let cargo_offset0 = usize::from(spec.cargo_offset_in_eval);
        let needs_rebase = cargo_offset0 > 0 || spec.cargo_chain.residues.len() != eval_len;
        let safe_holo_hits = filter_non_poly_unknown_holo_hits(
            self.structure_vault().map(std::sync::Arc::as_ref),
            spec.structural_hits,
        );
        // INV-CMM-3 + INV-W4C-CARGO-NORM-1 + INV-AUDIT-PARITY-3: derive Stage-1 secretory redox
        // context using boolean `has_construct_signal_peptide` (honoring unlocalized curated SPs
        // AND all 6 canonical recombinant leaders, including stripped leading secretory leaders on
        // `eval_chain` when `cargo_offset0 > 0`, while keeping `His6-TEV-Cargo` cytosolic).
        let cargo_has_sp = has_construct_signal_peptide(
            spec.cargo_chain.as_polypeptide_slice(),
            cargo_sp_override,
        ) || (cargo_offset0 > 0
            && has_construct_signal_peptide(
                spec.eval_chain.as_polypeptide_slice(),
                eval_sp_override,
            ));
        let redox_ctx =
            super::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(cargo_has_sp);
        let holo = self.resolve_validated_chain_holo_cofactors(
            &spec.cargo_chain.residues,
            pre_resolved_3d,
            afdb_p3d,
            safe_holo_hits.as_ref(),
            redox_ctx,
        );
        let cofactor_pocket_mask = if needs_rebase {
            FrameMask::from_vec(expand_bool_mask_at_offset(
                &holo.cofactor_pocket_mask,
                cargo_offset0,
                eval_len,
            ))
        } else {
            FrameMask::from_vec(holo.cofactor_pocket_mask)
        };
        let propagated_metal_cys_construct_indices = if needs_rebase {
            shift_usize_indices_at_offset(
                &holo.propagated_metal_cys_construct_indices,
                cargo_offset0,
                eval_len,
            )
        } else {
            holo.propagated_metal_cys_construct_indices
        };
        let verified_3d_cofactor_spans: Vec<super::holo_propagate::VerifiedHoloCofactor> =
            if needs_rebase {
                holo.verified_cofactor_spans
                    .into_iter()
                    .map(|e| e.shift_by(cargo_offset0, eval_len))
                    .collect()
            } else {
                holo.verified_cofactor_spans
            };
        let vetted_cofactor_contacts = if needs_rebase {
            holo.vetted_construct_contacts
                .shift_by(cargo_offset0, eval_len)
        } else {
            holo.vetted_construct_contacts
        };
        SpineHoloEvalResult {
            cofactor_pocket_mask,
            verified_3d_cofactors: holo.verified_cofactors,
            verified_3d_cofactor_spans,
            propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
        }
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
        let secondary_experimental_ref = resolved.secondary_experimental_ref.map(|mut sec_ref| {
            if needs_rebase {
                sec_ref.projection = sec_ref
                    .projection
                    .rebase_into_eval_frame(cargo_offset0, eval_len);
            }
            sec_ref
        });
        let holo = self.resolve_spine_holo_in_eval_frame(
            spec,
            resolved.cargo_sp_override,
            resolved.eval_sp_override,
            resolved.primary_3d.as_deref(),
            afdb_disorder_track.as_ref().map(|t| t.p3d.as_ref()),
        );

        let chain_slice = chain.as_polypeptide_slice();
        // INV-D2-DISULFIDE-METAL-PRECEDENCE-1 + INV-COF-SSOT-1: pass validated propagated holo
        // metal-Cys indices and direct-primary vetted contacts/codes into
        // `PrecomputedChainSpineCore::build_with_spec` BEFORE Step 2 `sg_disulfide_cys_mask`,
        // `anchors`, and `soluble_core_crop` execute.
        let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
            construct_slice: chain_slice,
            pre_resolved_3d: resolved.primary_3d.as_deref(),
            afdb_disorder_track,
            sp_override: resolved.eval_sp_override,
            curated_stored_tm_helices: resolved.eval_curated_stored_tm,
            propagated_metal_cys_construct_indices: &holo.propagated_metal_cys_construct_indices,
            vetted_cofactor_contacts: holo.vetted_cofactor_contacts.as_ref(),
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &holo.direct_primary_verified_cofactors,
        });
        let matched_motifs = scan_sequence_motifs_with_projected_3di(
            chain_slice,
            resolved.primary_3d.as_deref(),
            core.projection.as_ref(),
        );
        PrecomputedChainSpine {
            matched_motifs,
            pre_resolved_3d: resolved.primary_3d,
            secondary_experimental_ref,
            core,
            quaternary_interface_mask: FrameMask::falses(eval_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(eval_len),
            cofactor_pocket_mask: holo.cofactor_pocket_mask,
            vetted_cofactor_contacts: holo.vetted_cofactor_contacts,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
            propagated_metal_cys_construct_indices: holo.propagated_metal_cys_construct_indices,
            verified_3d_cofactors: holo.verified_3d_cofactors,
            verified_3d_cofactor_spans: holo.verified_3d_cofactor_spans,
            has_shared_3d_co_complex: false,
        }
    }

    fn clone_reusable_chain_spine(
        rep: &PrecomputedChainSpine,
        eval_len: usize,
    ) -> PrecomputedChainSpine {
        PrecomputedChainSpine {
            matched_motifs: rep.matched_motifs.clone(),
            pre_resolved_3d: rep.pre_resolved_3d.clone(),
            secondary_experimental_ref: rep.secondary_experimental_ref.clone(),
            core: rep.core.clone(),
            quaternary_interface_mask: FrameMask::falses(eval_len),
            interchain_3d_mask: FrameMask::falses(0),
            interchain_disulfide_mask: FrameMask::falses(eval_len),
            cofactor_pocket_mask: rep.cofactor_pocket_mask.clone(),
            vetted_cofactor_contacts: rep.vetted_cofactor_contacts.clone(),
            vetted_primary_atom_contacts: rep.vetted_primary_atom_contacts.clone(),
            direct_primary_verified_cofactors: rep.direct_primary_verified_cofactors.clone(),
            propagated_metal_cys_construct_indices: rep
                .propagated_metal_cys_construct_indices
                .clone(),
            verified_3d_cofactors: rep.verified_3d_cofactors.clone(),
            verified_3d_cofactor_spans: rep.verified_3d_cofactor_spans.clone(),
            has_shared_3d_co_complex: false,
        }
    }

    fn finalize_spine_quaternary_and_coiled_coil_masks(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
    ) {
        mark_pairwise_interchain_3d_interfaces(
            asm_input.prepared,
            spines,
            self.structure_vault().map(std::sync::Arc::as_ref),
        );
        self.mark_solved_assembly_interchain_3d_interfaces(asm_input, spines, p3d_cache);
        propagate_homotypic_partial_template_masks(asm_input.prepared, asm_input.partition, spines);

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
    }

    pub(crate) fn precompute_chain_spines(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        primary_clusters: &ChainClusterHitCsr,
        exact_member_anchors: &[Option<ExactMemberAnchor>],
        cluster_pin: crate::ClusterPin,
    ) -> Vec<PrecomputedChainSpine> {
        #[derive(Copy, Clone, PartialEq, Eq)]
        struct SpineClassKey {
            chain_kind: EvaluatedChainKind,
            cassette_strip_kind: CassetteStripKind,
            cargo_offset_in_eval: u16,
            target_cid: Option<ClusterId>,
        }

        let n = asm_input.prepared.len();
        let is_monomer = n == 1;
        let solved_targets = extract_solved_promotion_targets(
            asm_input,
            self.structure_vault().map(std::sync::Arc::as_ref),
        );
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
                let key = SpineClassKey {
                    chain_kind,
                    cassette_strip_kind: valid.cassette_strip_kind,
                    cargo_offset_in_eval: valid.cargo_offset_in_eval,
                    target_cid,
                };
                if let Some(&(_, donor_idx)) = class_built.iter().find(|&&(k, donor_idx)| {
                    k == key
                        && asm_input.prepared[donor_idx].eval_chain().residues
                            == valid.eval_chain.residues
                }) && let Some(donor) = spine_slots[donor_idx].as_ref()
                {
                    spine_slots[idx] = Some(Self::clone_reusable_chain_spine(donor, eval_len));
                    continue;
                }
                let catalog_entry = asm_input
                    .template_catalog
                    .and_then(|cat| cat.entries.get(idx))
                    .and_then(Option::as_ref);
                let spine = self.build_fresh_chain_spine(
                    &FreshChainSpineBuildSpec {
                        eval_chain: &valid.eval_chain,
                        cargo_chain: &valid.cargo_chain,
                        header_agnostic: class.is_multi_copy(),
                        cargo_offset_in_eval: valid.cargo_offset_in_eval,
                        cassette_strip_kind: valid.cassette_strip_kind,
                        chain_kind,
                        cluster_pin: chain_pin,
                        target_cid,
                        top_cluster_hit: primary_clusters.hits_for_chain(idx).first(),
                        exact_member_anchor: exact_member_anchors.get(idx).copied().flatten(),
                        structural_hits: asm_input.per_chain_hits.hits_for_chain(idx),
                        catalog_entry,
                        solved_targets: &class_solved_targets,
                    },
                    &mut p3d_cache,
                );
                spine_slots[idx] = Some(spine);
                class_built.push((key, idx));
            }
        }

        let mut spines: Vec<PrecomputedChainSpine> = spine_slots
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                s.unwrap_or_else(|| {
                    PrecomputedChainSpine::empty_short_circuit(
                        asm_input.prepared[i].eval_chain().residues.len(),
                    )
                })
            })
            .collect();
        self.finalize_spine_quaternary_and_coiled_coil_masks(
            asm_input,
            &mut spines,
            &mut p3d_cache,
        );
        spines
    }
}
