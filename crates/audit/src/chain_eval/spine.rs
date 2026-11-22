//! Precomputed Per-Chain 3D Spines, Guarded Quaternary Interface Masks, and Homolog TM Refutation.

use super::motifs::scan_sequence_motifs_with_projected_3di;
use super::{ChainAuditExecutionMode, PrecomputedChainSpine};
use crate::ExactMemberAnchor;
use crate::ExactMemberMatchFrame;
use crate::dto::SharedPdbAssemblyDto;
use crate::projection::AtomConstructProjection;
use crate::sibling_assembly::{
    MIN_QUATERNARY_CA_CONTACTS, QUATERNARY_CA_CONTACT_DIST_A, ResolvedAssemblyChain,
    SubunitEquivalencePartition, has_min_interchain_ca_contacts, transform_backbone_atoms,
};
use crate::surface_and_rescue::{PrecomputedChainSpineCore, single_non_signal_tm_span};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    TopologySpanKind, compute_soluble_core_crop_ignoring_tm_with_sp,
    compute_soluble_core_crop_with_anchors_sp_and_intent, count_tm_helices_19_with_sp,
};
use pvault_core::types::{
    ASM_OP_BIOMT_ASSEMBLY1, ClusterId, P3dChainId, PolypeptideSlice, RawAssemblyOp,
    RawChainAssemblyMeta, Residue, SeqId, TOPOLOGY_TM_SENTINEL, unpack_topology_sp,
    unpack_topology_tm,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::ChainClusterHitCsr;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Cohesive inputs for Stage-5 solved-assembly quaternary interface masking (`INV-3`).
pub(crate) struct AssemblyInterfaceMaskInput<'a> {
    pub(crate) parsed_chains: &'a [ParsedFastaChain],
    pub(crate) shared_pdb_assemblies: &'a [SharedPdbAssemblyDto],
    pub(crate) resolved_assembly_chains: &'a BTreeMap<(String, String), ResolvedAssemblyChain>,
    pub(crate) partition: &'a SubunitEquivalencePartition,
    pub(crate) per_chain_hits: &'a pvault_query::service::colabfold::ChainStructuralHitCsr,
}

/// Borrowed coordinates, construct projection, and mutable interface + inter-chain disulfide masks
/// for one chain in a 3D contact pair (`INV-2`, `INV-3`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
///
/// Designed for reuse by both ASU chain pairs and virtual `SE(3)` biological-assembly mates.
pub(crate) struct InterfaceChainProjection<'a> {
    pub(crate) atoms: &'a [BackboneResidueAtoms],
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) projection: &'a AtomConstructProjection,
    pub(crate) mask: &'a mut [bool],
    pub(crate) disulfide_mask: &'a mut [bool],
}

fn prepare_interchain_disulfide_buffers<'a>(
    atoms: &[BackboneResidueAtoms],
    p3d_ctx: &'a PrecomputedCluster3d,
    construct_residues: &'a [Residue],
    proj: &AtomConstructProjection,
) -> (Cow<'a, [Residue]>, Option<Vec<bool>>) {
    let active = p3d_ctx.active_3d_residues();
    let atom_len = atoms.len();
    let overlaid = if proj.is_identity && construct_residues.len() >= atom_len {
        Cow::Borrowed(&construct_residues[..atom_len])
    } else {
        let mut buf = active[..atom_len.min(active.len())].to_vec();
        for (a_idx, &opt_q) in proj.atom_to_construct.iter().enumerate() {
            if let Some(q_idx) = opt_q
                && let (Some(dst), Some(&src)) = (buf.get_mut(a_idx), construct_residues.get(q_idx))
            {
                *dst = src;
            }
        }
        Cow::Owned(buf)
    };
    let exclude_mask = (!proj.is_identity || construct_residues.len() < atom_len).then(|| {
        (0..atom_len)
            .map(|a| proj.atom_to_construct.get(a).copied().flatten().is_none())
            .collect()
    });
    (overlaid, exclude_mask)
}

fn project_interchain_3d_disulfide_pair(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) {
    let (res_a, excl_a) = prepare_interchain_disulfide_buffers(
        chain_a.atoms,
        chain_a.p3d_ctx,
        chain_a.construct_residues,
        chain_a.projection,
    );
    let (res_b, excl_b) = prepare_interchain_disulfide_buffers(
        chain_b.atoms,
        chain_b.p3d_ctx,
        chain_b.construct_residues,
        chain_b.projection,
    );
    let in_a = pvault_3d::InterchainDisulfideChainInput {
        atoms: chain_a.atoms,
        residues: res_a.as_ref(),
        chi_frame: Some(&chain_a.p3d_ctx.resolved_3d.ensemble.state0),
        native_residues: (!chain_a.projection.is_identity)
            .then_some(chain_a.p3d_ctx.active_3d_residues()),
        exclude_mask: excl_a.as_deref(),
    };
    let in_b = pvault_3d::InterchainDisulfideChainInput {
        atoms: chain_b.atoms,
        residues: res_b.as_ref(),
        chi_frame: Some(&chain_b.p3d_ctx.resolved_3d.ensemble.state0),
        native_residues: (!chain_b.projection.is_identity)
            .then_some(chain_b.p3d_ctx.active_3d_residues()),
        exclude_mask: excl_b.as_deref(),
    };
    if chain_a.projection.is_identity && chain_b.projection.is_identity {
        let _ = pvault_3d::mark_interchain_3d_disulfide_pair(
            &in_a,
            &in_b,
            chain_a.disulfide_mask,
            chain_b.disulfide_mask,
        );
    } else {
        let mut atom_ss_a = vec![false; chain_a.atoms.len()];
        let mut atom_ss_b = vec![false; chain_b.atoms.len()];
        if pvault_3d::mark_interchain_3d_disulfide_pair(
            &in_a,
            &in_b,
            &mut atom_ss_a,
            &mut atom_ss_b,
        ) > 0
        {
            chain_a
                .projection
                .project_atom_mask_to_construct(&atom_ss_a, chain_a.disulfide_mask);
            chain_b
                .projection
                .project_atom_mask_to_construct(&atom_ss_b, chain_b.disulfide_mask);
        }
    }
}

/// Projects inter-chain 3D contacts (`pvault_3d::mark_interchain_3d_interface_pair`) and covalent
/// inter-chain disulfide bridges (`pvault_3d::mark_interchain_3d_disulfide_pair`) onto both
/// construct masks strictly when the pair passes the `>= 10` inter-chain $C_\alpha \le 8.0\text{ \AA}$
/// crystal-packing guard (`INV-2`, `INV-3`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
pub(crate) fn project_interchain_3d_contact_pair(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) -> bool {
    if !has_min_interchain_ca_contacts(
        chain_a.atoms,
        chain_b.atoms,
        QUATERNARY_CA_CONTACT_DIST_A,
        MIN_QUATERNARY_CA_CONTACTS,
    ) {
        return false;
    }
    if chain_a.projection.is_identity && chain_b.projection.is_identity {
        pvault_3d::mark_interchain_3d_interface_pair(
            chain_a.atoms,
            chain_a.mask,
            chain_b.atoms,
            chain_b.mask,
        );
    } else {
        let mut atom_mask_a = vec![false; chain_a.atoms.len()];
        let mut atom_mask_b = vec![false; chain_b.atoms.len()];
        pvault_3d::mark_interchain_3d_interface_pair(
            chain_a.atoms,
            &mut atom_mask_a,
            chain_b.atoms,
            &mut atom_mask_b,
        );
        chain_a
            .projection
            .project_atom_mask_to_construct(&atom_mask_a, chain_a.mask);
        chain_b
            .projection
            .project_atom_mask_to_construct(&atom_mask_b, chain_b.mask);
    }
    project_interchain_3d_disulfide_pair(chain_a, chain_b);
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpineReuseDecision {
    Reuse(usize),
    ComputeFresh {
        record_unpinned_for_rep: Option<usize>,
    },
}

/// Applies intent-oriented Type-I (`SP + 1 TM`) soluble core cropping (`INV-D2-TYPE1-CROP-ORIENTATION-9`):
/// `Secreted` targets the pre-TM1 ectodomain, while `Cytosolic` targets the post-TM1 intracellular
/// domain when it contains a folded core (`>= 40 aa` 3D-structured whenever `>= 50%` quality-annotated
/// 3D coverage exists, falling back cleanly to the largest soluble core on disordered tails such as
/// `DAG1_HUMAN` `775..=895` at `pLDDT = 35`).
fn apply_type1_intent_oriented_crop(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) {
    let Some(tm1_span) = crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .map(|s| s.span)
    else {
        return;
    };
    let use_intent_crop = match intent {
        ConstructCompartmentIntent::Secreted => true,
        ConstructCompartmentIntent::Cytosolic => {
            let intra_start_1b = tm1_span.end_1based().saturating_add(1);
            let folded_3d = spine
                .pre_resolved_3d
                .as_deref()
                .zip(spine.core.projection.as_ref())
                .and_then(|(p3d, proj)| {
                    crate::crop_3d::has_folded_3d_intracellular_core(
                        p3d,
                        proj,
                        construct_slice.len(),
                        intra_start_1b,
                        &spine.core.anchors,
                    )
                });
            folded_3d != Some(false)
        }
        ConstructCompartmentIntent::Membrane => false,
    };
    if !use_intent_crop {
        return;
    }
    *crop = compute_soluble_core_crop_with_anchors_sp_and_intent(
        construct_slice,
        &spine.core.anchors,
        spine.core.sp_override,
        intent,
    );
    if let (Some(p3d), Some(proj)) = (
        spine.pre_resolved_3d.as_deref(),
        spine.core.projection.as_ref(),
    ) {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            crop,
            construct_slice.len(),
            p3d,
            proj,
            &spine.core.anchors,
            None,
        );
    }
}

type AssemblyChainArg<'a> = (
    usize,
    &'a PrecomputedCluster3d,
    &'a AtomConstructProjection,
    &'a [BackboneResidueAtoms],
);

fn project_ordered_assembly_pair(
    parsed_chains: &[ParsedFastaChain],
    spines: &mut [PrecomputedChainSpine],
    a: AssemblyChainArg<'_>,
    b: AssemblyChainArg<'_>,
    disulfide_only: bool,
) -> bool {
    let ((lo, p3d_lo, proj_lo, atoms_lo), (hi, p3d_hi, proj_hi, atoms_hi)) =
        if a.0 < b.0 { (a, b) } else { (b, a) };
    let (left, right) = spines.split_at_mut(hi);
    let mut ca = InterfaceChainProjection {
        atoms: atoms_lo,
        p3d_ctx: p3d_lo,
        construct_residues: &parsed_chains[lo].residues,
        projection: proj_lo,
        mask: &mut left[lo].quaternary_interface_mask,
        disulfide_mask: &mut left[lo].interchain_disulfide_mask,
    };
    let mut cb = InterfaceChainProjection {
        atoms: atoms_hi,
        p3d_ctx: p3d_hi,
        construct_residues: &parsed_chains[hi].residues,
        projection: proj_hi,
        mask: &mut right[0].quaternary_interface_mask,
        disulfide_mask: &mut right[0].interchain_disulfide_mask,
    };
    if disulfide_only {
        project_interchain_3d_disulfide_pair(&mut ca, &mut cb);
        false
    } else {
        project_interchain_3d_contact_pair(&mut ca, &mut cb)
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_chain_curated_sp_context(
        self,
        chain_residues: &[Residue],
        top_hit: Option<&TransitiveClusterHit>,
        exact_member_anchor: Option<ExactMemberAnchor>,
    ) -> (SignalPeptideOverride, Option<u8>) {
        if !self.reader().has_curated_signal_peptide() {
            return (SignalPeptideOverride::Predicted, None);
        }
        let anchor = exact_member_anchor.or_else(|| {
            top_hit
                .filter(|h| {
                    h.pct_id_aligned == 100
                        && h.cov_query == 100
                        && usize::from(h.centroid_len) == chain_residues.len()
                })
                .map(|h| h.centroid_seq_id)
                .filter(|&sid| {
                    self.reader()
                        .decode_sequence(sid)
                        .is_ok_and(|seq| seq == chain_residues)
                })
                .map(|seq_id| ExactMemberAnchor {
                    seq_id,
                    match_frame: ExactMemberMatchFrame::FullLengthVerbatim,
                })
        });
        let Some(anchor) = anchor else {
            return (SignalPeptideOverride::Predicted, None);
        };
        let view = self.reader().index_view();
        let Some(soa) = view.soa_biophys() else {
            return (SignalPeptideOverride::Predicted, None);
        };
        let raw = soa.raw_seq_biophys(anchor.seq_id.get() as usize);
        let sp_flag = unpack_topology_sp(raw.topology_q);
        let stored_tm = unpack_topology_tm(raw.topology_q);
        match anchor.match_frame {
            ExactMemberMatchFrame::FullLengthVerbatim
            | ExactMemberMatchFrame::CTermCassetteStripped => (
                SignalPeptideOverride::curated_flag(sp_flag),
                (stored_tm < TOPOLOGY_TM_SENTINEL).then_some(stored_tm),
            ),
            // INV-D1-EXACT-ANCHOR-4: when an N-terminal synthetic cassette shifts coordinates,
            // never force `Curated { has_signal_peptide: true }` at construct residue 1 so
            // `resolve_cassette_signal_peptide` localizes buried SPs cleanly at `sp_start > 1`.
            ExactMemberMatchFrame::NTermCassetteShifted => {
                if sp_flag {
                    (SignalPeptideOverride::Predicted, None)
                } else {
                    (SignalPeptideOverride::curated_flag(false), None)
                }
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "tm_score in [0.0, 1.0] scaled by 1000 fits cleanly in i32"
    )]
    fn resolve_stage5_structural_3d_fallback(
        self,
        chain_residues: &[Residue],
        structural_hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
    ) -> Option<PrecomputedCluster3d> {
        let mut eligible: Vec<&pvault_storage::p3d::P3dStructuralSearchHitDto> = structural_hits
            .iter()
            .filter(|h| h.pct_id_1d >= 40 && h.cov_query >= 50)
            .collect();
        if eligible.is_empty() {
            return None;
        }
        eligible.sort_unstable_by_key(|h| {
            let tm_milli = (h.tm_score.clamp(0.0, 1.0) * 1000.0).round() as i32;
            (
                core::cmp::Reverse(h.pct_id_1d),
                core::cmp::Reverse(h.cov_query),
                core::cmp::Reverse(pvault_core::types::StructureSource::is_experimental_label(
                    &h.source,
                )),
                core::cmp::Reverse(tm_milli),
                h.chain_id,
            )
        });
        for hit in eligible {
            let Some(p3d_cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            let Some(loaded) = self.load_p3d_chain_as_precomputed(p3d_cid) else {
                continue;
            };
            if VaultService::<S>::precomputed_3d_matches_construct_homology(&loaded, chain_residues)
            {
                return Some(loaded);
            }
        }
        None
    }

    fn build_fresh_chain_spine(
        self,
        chain: &ParsedFastaChain,
        execution_mode: ChainAuditExecutionMode,
        target_cid: Option<ClusterId>,
        top_cluster_hit: Option<&TransitiveClusterHit>,
        exact_member_anchor: Option<ExactMemberAnchor>,
        structural_hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
    ) -> PrecomputedChainSpine {
        if execution_mode == ChainAuditExecutionMode::NucleotideLikeShortCircuit {
            return PrecomputedChainSpine::empty_short_circuit(chain.residues.len());
        }
        let pre_resolved_3d = if execution_mode == ChainAuditExecutionMode::FullProtein {
            self.resolve_chain_precomputed_3d(&chain.header, &chain.residues, target_cid)
                .or_else(|| {
                    self.resolve_stage5_structural_3d_fallback(&chain.residues, structural_hits)
                })
                .map(std::sync::Arc::new)
        } else {
            None
        };
        let chain_slice = chain.as_polypeptide_slice();
        let (sp_override, curated_stored_tm) =
            if execution_mode == ChainAuditExecutionMode::FullProtein {
                self.resolve_chain_curated_sp_context(
                    &chain.residues,
                    top_cluster_hit,
                    exact_member_anchor,
                )
            } else {
                (SignalPeptideOverride::Predicted, None)
            };
        let holo = if execution_mode == ChainAuditExecutionMode::FullProtein {
            self.resolve_validated_chain_holo_cofactors(
                &chain.residues,
                pre_resolved_3d.as_deref(),
                structural_hits,
            )
        } else {
            super::holo_propagate::ValidatedHoloCofactorResult {
                cofactor_pocket_mask: vec![false; chain.residues.len()],
                verified_cofactors: Vec::new(),
                propagated_metal_cys_construct_indices: Vec::new(),
            }
        };
        // INV-D2-DISULFIDE-METAL-PRECEDENCE-1: pass validated propagated holo metal-Cys indices
        // into `PrecomputedChainSpineCore::build_with_sp_and_propagated_metal` BEFORE Step 2
        // `sg_disulfide_cys_mask`, `anchors`, and `soluble_core_crop` execute.
        let core = PrecomputedChainSpineCore::build_with_sp_and_propagated_metal(
            chain_slice,
            pre_resolved_3d.as_deref(),
            sp_override,
            curated_stored_tm,
            &holo.propagated_metal_cys_construct_indices,
        );
        let matched_motifs = scan_sequence_motifs_with_projected_3di(
            chain_slice,
            pre_resolved_3d.as_deref(),
            core.projection.as_ref(),
        );
        PrecomputedChainSpine {
            matched_motifs,
            pre_resolved_3d,
            core,
            quaternary_interface_mask: vec![false; chain.residues.len()],
            interchain_3d_mask: Vec::new(),
            interchain_disulfide_mask: vec![false; chain.residues.len()],
            cofactor_pocket_mask: holo.cofactor_pocket_mask,
            verified_3d_cofactors: holo.verified_cofactors,
        }
    }

    pub(crate) fn precompute_chain_spines(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        primary_clusters: &ChainClusterHitCsr,
        exact_member_anchors: &[Option<ExactMemberAnchor>],
        explicit_cid: Option<ClusterId>,
        chain_modes: &[ChainAuditExecutionMode],
    ) -> Vec<PrecomputedChainSpine> {
        let parsed_chains = asm_input.parsed_chains;
        let mut spines: Vec<PrecomputedChainSpine> = Vec::with_capacity(parsed_chains.len());
        let mut target_cids: Vec<Option<ClusterId>> = Vec::with_capacity(parsed_chains.len());
        let mut reuse_cache = crate::CrossHeaderReuseCache::new(parsed_chains.len());

        for (idx, chain) in parsed_chains.iter().enumerate() {
            let mode = chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein);
            if mode == ChainAuditExecutionMode::NucleotideLikeShortCircuit {
                target_cids.push(None);
                spines.push(PrecomputedChainSpine::empty_short_circuit(
                    chain.residues.len(),
                ));
                continue;
            }
            let forced_cid = (idx == 0).then_some(explicit_cid).flatten();
            let target_cid = forced_cid.or_else(|| {
                primary_clusters
                    .hits_for_chain(idx)
                    .first()
                    .map(|h| h.cluster_id)
            });
            target_cids.push(target_cid);

            let record_unpinned_for_rep = match self.resolve_spine_reuse_decision(
                &mut reuse_cache,
                asm_input,
                &spines,
                &target_cids,
                idx,
            ) {
                SpineReuseDecision::Reuse(donor)
                    if chain_modes
                        .get(donor)
                        .copied()
                        .unwrap_or(ChainAuditExecutionMode::FullProtein)
                        == mode =>
                {
                    let rep = &spines[donor];
                    spines.push(PrecomputedChainSpine {
                        matched_motifs: rep.matched_motifs.clone(),
                        pre_resolved_3d: rep.pre_resolved_3d.clone(),
                        core: rep.core.clone(),
                        quaternary_interface_mask: vec![false; chain.residues.len()],
                        interchain_3d_mask: Vec::new(),
                        interchain_disulfide_mask: vec![false; chain.residues.len()],
                        cofactor_pocket_mask: rep.cofactor_pocket_mask.clone(),
                        verified_3d_cofactors: rep.verified_3d_cofactors.clone(),
                    });
                    continue;
                }
                SpineReuseDecision::Reuse(_) => None,
                SpineReuseDecision::ComputeFresh {
                    record_unpinned_for_rep,
                } => record_unpinned_for_rep,
            };

            let spine = self.build_fresh_chain_spine(
                chain,
                mode,
                target_cid,
                primary_clusters.hits_for_chain(idx).first(),
                exact_member_anchors.get(idx).copied().flatten(),
                asm_input.per_chain_hits.hits_for_chain(idx),
            );
            spines.push(spine);
            if let Some(rep_idx) = record_unpinned_for_rep {
                reuse_cache.record_unpinned_donor(rep_idx, idx);
            }
        }

        mark_pairwise_interchain_3d_interfaces(
            parsed_chains,
            &mut spines,
            self.structure_vault().map(std::sync::Arc::as_ref),
        );
        let mapped_chains =
            self.mark_solved_assembly_interchain_3d_interfaces(asm_input, &mut spines);
        propagate_homotypic_partial_template_masks(
            asm_input.partition,
            &mapped_chains,
            &mut spines,
        );

        for (idx, (sp, chain)) in spines.iter_mut().zip(parsed_chains).enumerate() {
            if !chain_modes
                .get(idx)
                .copied()
                .unwrap_or(ChainAuditExecutionMode::FullProtein)
                .is_valid_protein()
            {
                continue;
            }
            sp.interchain_3d_mask
                .clone_from(&sp.quaternary_interface_mask);
            sp.core
                .soluble_core_crop
                .mark_canonical_coiled_coil_heptad_mask(
                    &chain.residues,
                    &mut sp.quaternary_interface_mask,
                );
        }
        spines
    }

    fn resolve_spine_reuse_decision(
        self,
        reuse_cache: &mut crate::CrossHeaderReuseCache,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &[PrecomputedChainSpine],
        target_cids: &[Option<ClusterId>],
        idx: usize,
    ) -> SpineReuseDecision {
        let rep_idx = asm_input
            .partition
            .chain_to_rep_idx
            .get(idx)
            .copied()
            .unwrap_or(idx);
        if rep_idx >= idx {
            return SpineReuseDecision::ComputeFresh {
                record_unpinned_for_rep: None,
            };
        }
        let parsed_chains = asm_input.parsed_chains;
        let target_cid = target_cids[idx];
        let chain = &parsed_chains[idx];
        let rep_same_target = target_cids[rep_idx] == target_cid;
        let exact_seq_hash_resolved = rep_same_target
            && spines[rep_idx].pre_resolved_3d.is_some()
            && self.structure_vault().is_some_and(|p3d| {
                p3d.contains_join(pvault_storage::p3d::CrossTableJoinKey::BySeqHash(
                    pvault_core::types::SeqHash64::compute(&chain.residues),
                ))
            });
        if (rep_same_target && chain.header == parsed_chains[rep_idx].header)
            || exact_seq_hash_resolved
        {
            return SpineReuseDecision::Reuse(rep_idx);
        }
        match reuse_cache.check_unpinned_reuse(self, parsed_chains, rep_idx, idx) {
            crate::CrossHeaderReuseState::ReuseUnpinned(donor)
                if target_cids[donor] == target_cid =>
            {
                SpineReuseDecision::Reuse(donor)
            }
            crate::CrossHeaderReuseState::FreshUnpinned => SpineReuseDecision::ComputeFresh {
                record_unpinned_for_rep: Some(rep_idx),
            },
            crate::CrossHeaderReuseState::ReuseUnpinned(_)
            | crate::CrossHeaderReuseState::Pinned => SpineReuseDecision::ComputeFresh {
                record_unpinned_for_rep: None,
            },
        }
    }

    fn mark_solved_assembly_interchain_3d_interfaces(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &mut [PrecomputedChainSpine],
    ) -> Vec<bool> {
        let mut mapped_chains = vec![false; spines.len()];
        if asm_input.parsed_chains.len() < 2 || asm_input.shared_pdb_assemblies.is_empty() {
            return mapped_chains;
        }
        // Prioritize solved co-complex assemblies with the highest minimum subunit coverage so
        // full-length crystal complexes (e.g., Fab complexes modeling terminal CH1–CL hinge Cys)
        // are applied ahead of truncated complexes with disordered termini.
        let mut order: Vec<usize> = (0..asm_input.shared_pdb_assemblies.len()).collect();
        order.sort_by(|&ia, &ib| {
            let a = &asm_input.shared_pdb_assemblies[ia];
            let b = &asm_input.shared_pdb_assemblies[ib];
            let min_cov_a = a
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .min()
                .unwrap_or(0);
            let min_cov_b = b
                .subunit_mappings
                .iter()
                .map(|m| m.cov_query)
                .min()
                .unwrap_or(0);
            let sum_cov_a: u32 = a
                .subunit_mappings
                .iter()
                .map(|m| u32::from(m.cov_query))
                .sum();
            let sum_cov_b: u32 = b
                .subunit_mappings
                .iter()
                .map(|m| u32::from(m.cov_query))
                .sum();
            min_cov_b
                .cmp(&min_cov_a)
                .then_with(|| sum_cov_b.cmp(&sum_cov_a))
                .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
                .then_with(|| ia.cmp(&ib))
        });

        let mut applied_assemblies = 0usize;
        for idx in order {
            let asm = &asm_input.shared_pdb_assemblies[idx];
            if asm.subunit_mappings.len() < 2 {
                continue;
            }
            let first_pdb_chain = &asm.subunit_mappings[0].pdb_chain;
            if !asm
                .subunit_mappings
                .iter()
                .any(|m| m.pdb_chain != *first_pdb_chain)
            {
                continue;
            }
            if applied_assemblies < 2 {
                let applied = self.apply_solved_assembly_interfaces(
                    asm_input,
                    asm,
                    spines,
                    &mut mapped_chains,
                    false,
                );
                if applied {
                    applied_assemblies += 1;
                }
            } else {
                let min_id = asm
                    .subunit_mappings
                    .iter()
                    .map(|m| m.pct_id_1d)
                    .min()
                    .unwrap_or(0);
                let any_unmarked_cys =
                    asm_input
                        .parsed_chains
                        .iter()
                        .zip(spines.iter())
                        .any(|(ch, sp)| {
                            ch.residues.iter().enumerate().any(|(i, &r)| {
                                r == Residue::C
                                    && !sp
                                        .interchain_disulfide_mask
                                        .get(i)
                                        .copied()
                                        .unwrap_or(false)
                            })
                        });
                if min_id >= 80 && any_unmarked_cys {
                    let _ = self.apply_solved_assembly_interfaces(
                        asm_input,
                        asm,
                        spines,
                        &mut mapped_chains,
                        true,
                    );
                }
            }
        }
        mapped_chains
    }

    fn apply_solved_assembly_interfaces(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        asm: &SharedPdbAssemblyDto,
        spines: &mut [PrecomputedChainSpine],
        mapped_chains: &mut [bool],
        disulfide_only: bool,
    ) -> bool {
        let mut loaded_p3d: BTreeMap<P3dChainId, PrecomputedCluster3d> = BTreeMap::new();
        let mut entries: Vec<(usize, &str, ResolvedAssemblyChain, AtomConstructProjection)> =
            Vec::with_capacity(asm.subunit_mappings.len());

        for mapping in &asm.subunit_mappings {
            let Some(q_idx) = mapping
                .query_chain_id
                .checked_sub(1)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if q_idx >= asm_input.parsed_chains.len() || q_idx >= spines.len() {
                continue;
            }
            let Some(&resolved) = asm_input
                .resolved_assembly_chains
                .get(&(asm.pdb_id.clone(), mapping.pdb_chain.clone()))
            else {
                continue;
            };
            let source_cid = resolved.source_cid;
            if let std::collections::btree_map::Entry::Vacant(slot) = loaded_p3d.entry(source_cid)
                && let Some(p3d_ctx) = self.load_p3d_chain_as_precomputed(source_cid)
            {
                slot.insert(p3d_ctx);
            }
            let Some(p3d_ctx) = loaded_p3d.get(&source_cid) else {
                continue;
            };
            let proj =
                AtomConstructProjection::build(p3d_ctx, &asm_input.parsed_chains[q_idx].residues);
            entries.push((q_idx, mapping.pdb_chain.as_str(), resolved, proj));
        }

        let entry_atoms: Vec<Option<Cow<'_, [BackboneResidueAtoms]>>> = entries
            .iter()
            .map(|&(_, _, resolved, _)| {
                let p3d_ctx = loaded_p3d.get(&resolved.source_cid)?;
                Some(match resolved.se3_op {
                    Some(op) => Cow::Owned(transform_backbone_atoms(&p3d_ctx.atoms0, &op)),
                    None => Cow::Borrowed(p3d_ctx.atoms0.as_slice()),
                })
            })
            .collect();

        let mut any_contact = false;
        for a in 0..entries.len() {
            for b in (a + 1)..entries.len() {
                let (ci, chain_i, res_i, ref proj_i) = entries[a];
                let (cj, chain_j, res_j, ref proj_j) = entries[b];
                if ci == cj || chain_i == chain_j {
                    continue;
                }
                let (Some(atoms_i), Some(atoms_j)) = (&entry_atoms[a], &entry_atoms[b]) else {
                    continue;
                };
                let (Some(p3d_i), Some(p3d_j)) = (
                    loaded_p3d.get(&res_i.source_cid),
                    loaded_p3d.get(&res_j.source_cid),
                ) else {
                    continue;
                };
                if project_ordered_assembly_pair(
                    asm_input.parsed_chains,
                    spines,
                    (ci, p3d_i, proj_i, atoms_i.as_ref()),
                    (cj, p3d_j, proj_j, atoms_j.as_ref()),
                    disulfide_only,
                ) {
                    mapped_chains[ci] = true;
                    mapped_chains[cj] = true;
                    any_contact = true;
                }
            }
        }
        any_contact
    }

    pub(super) fn resolve_initial_crop_and_tm_refutation(
        self,
        construct_slice: PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        top_hit: Option<&TransitiveClusterHit>,
        spine: &PrecomputedChainSpine,
        bio: &mut BiophysicsSummaryDto,
    ) -> (SolubleCoreCropDto, bool) {
        if intent == ConstructCompartmentIntent::Membrane {
            let crop = compute_soluble_core_crop_with_anchors_sp_and_intent(
                construct_slice,
                &spine.core.anchors,
                spine.core.sp_override,
                intent,
            );
            if crop.signal_peptide_cleavage_pos.is_some() {
                bio.has_signal_peptide = true;
            }
            if let Some(stored_tm) = spine.core.curated_stored_tm_helices
                && bio.has_signal_peptide
                && crop.signal_peptide_cleavage_pos.is_none()
            {
                bio.tm_helices = stored_tm;
            } else {
                let tm_count = crop
                    .topology_spans
                    .iter()
                    .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
                    .count();
                bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
            }
            return (crop, false);
        }
        let mut crop = spine.core.soluble_core_crop.clone();
        if crop.signal_peptide_cleavage_pos.is_some() {
            bio.has_signal_peptide = true;
        }
        if spine.core.tm_refuted {
            bio.tm_helices = 0;
            return (crop, true);
        }
        if let Some(stored_tm) = spine.core.curated_stored_tm_helices
            && bio.has_signal_peptide
            && crop.signal_peptide_cleavage_pos.is_none()
        {
            bio.tm_helices = stored_tm;
        } else {
            let tm_count = crop
                .topology_spans
                .iter()
                .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
                .count();
            bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
        }
        if bio.has_signal_peptide && bio.tm_helices == 1 {
            apply_type1_intent_oriented_crop(construct_slice, intent, spine, &mut crop);
        }
        if let Some(tm_span) = single_non_signal_tm_span(&crop)
            && !bio.has_signal_peptide
            && crop.primary_tm_peak_score().is_some_and(|s| s < 2.50)
            && self.is_single_internal_tm_refuted_by_homologs(
                construct_slice.residues(),
                tm_span,
                top_hit,
            )
        {
            crop = compute_soluble_core_crop_ignoring_tm_with_sp(
                construct_slice,
                &spine.core.anchors,
                spine.core.sp_override,
            );
            bio.tm_helices = 0;
            return (crop, true);
        }
        (crop, false)
    }

    fn is_single_internal_tm_refuted_by_homologs(
        self,
        residues: &[Residue],
        tm_span_1based: [u16; 2],
        top_hit: Option<&TransitiveClusterHit>,
    ) -> bool {
        let [tm_s, tm_e] = tm_span_1based;
        if tm_s <= 35 || usize::from(tm_e).saturating_add(15) >= residues.len() {
            return false;
        }
        let Some(hit) = top_hit.filter(|h| h.pct_id_aligned >= 35 && h.cov_query >= 70) else {
            return false;
        };
        let curated_sp = self.reader().has_curated_signal_peptide();
        let view = self.reader().index_view();
        let soa_opt = view.soa_biophys();
        let range = view.cluster_seq_id_range(hit.cluster_id);
        let mut cluster_cache = None;
        let mut scratch = Vec::new();
        let mut decoded = 0usize;
        let mut zero_tm = 0usize;
        for raw_sid in range.take(24) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if self
                .reader()
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_err()
                || scratch == residues
            {
                continue;
            }
            decoded += 1;
            let tm_helices = if curated_sp && let Some(ref soa) = soa_opt {
                let raw = soa.raw_seq_biophys(raw_sid as usize);
                let stored_tm = unpack_topology_tm(raw.topology_q);
                if stored_tm < TOPOLOGY_TM_SENTINEL {
                    stored_tm
                } else {
                    let termini = self.reader().seq_termini_at(sid);
                    count_tm_helices_19_with_sp(
                        PolypeptideSlice::with_termini(&scratch, termini),
                        SignalPeptideOverride::curated_flag(unpack_topology_sp(raw.topology_q)),
                    )
                }
            } else {
                let termini = self.reader().seq_termini_at(sid);
                count_tm_helices_19_with_sp(
                    PolypeptideSlice::with_termini(&scratch, termini),
                    SignalPeptideOverride::Predicted,
                )
            };
            if tm_helices == 0 {
                zero_tm += 1;
            }
            if decoded >= 8 {
                break;
            }
        }
        decoded >= 3 && zero_tm * 4 >= decoded * 3
    }
}

fn propagate_homotypic_partial_template_masks(
    partition: &SubunitEquivalencePartition,
    mapped_chains: &[bool],
    spines: &mut [PrecomputedChainSpine],
) {
    for &rep_idx in &partition.unique_rep_indices {
        let members: Vec<usize> = partition
            .chain_to_rep_idx
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| (r == rep_idx && i < spines.len()).then_some(i))
            .collect();
        if members.len() < 2 {
            continue;
        }
        let mapped_count = members.iter().filter(|&&i| mapped_chains[i]).count();
        if mapped_count == 0 || mapped_count == members.len() {
            continue;
        }
        let mask_len = spines[rep_idx].quaternary_interface_mask.len();
        let mut union_mask = vec![false; mask_len];
        let mut union_ss_mask = vec![false; mask_len];
        let mut any_set = false;
        for &m in &members {
            if !mapped_chains[m] {
                continue;
            }
            for (dst, &src) in union_mask
                .iter_mut()
                .zip(&spines[m].quaternary_interface_mask)
            {
                if src {
                    *dst = true;
                    any_set = true;
                }
            }
            for (dst, &src) in union_ss_mask
                .iter_mut()
                .zip(&spines[m].interchain_disulfide_mask)
            {
                if src {
                    *dst = true;
                    any_set = true;
                }
            }
        }
        if !any_set {
            continue;
        }
        for &u in &members {
            if mapped_chains[u] {
                continue;
            }
            for (dst, &src) in spines[u]
                .quaternary_interface_mask
                .iter_mut()
                .zip(&union_mask)
            {
                *dst |= src;
            }
            for (dst, &src) in spines[u]
                .interchain_disulfide_mask
                .iter_mut()
                .zip(&union_ss_mask)
            {
                *dst |= src;
            }
        }
    }
}

#[inline]
fn is_exact_identity_op(op: &RawAssemblyOp) -> bool {
    const IDENTITY_ROT: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    op.rot_3x3
        .iter()
        .zip(IDENTITY_ROT)
        .all(|(&a, b)| (a - b).abs() <= f32::EPSILON)
        && op.trans.iter().all(|&v| v.abs() <= f32::EPSILON)
}

fn resolve_precomputed_p3d_cid_and_meta(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pre: &PrecomputedCluster3d,
) -> Option<(P3dChainId, RawChainAssemblyMeta)> {
    let prim = pre.resolved_3d.primary_accession.as_deref()?;
    let cid = p3d
        .metadata()
        .lookup_accession(prim)
        .and_then(|sid| P3dChainId::new(sid.get()))?;
    let meta = p3d.chain_assembly_meta(cid)?;
    Some((cid, meta))
}

/// Canonical permutation-invariant pairwise expansion limits (`<= 64` pairs total, `INV-ASM-ENTRY-4`).
///
/// Orders `(len_i, cid_i)` vs. `(len_j, cid_j)` canonically so `[A, B]` and `[B, A]` FASTA
/// submissions evaluate the exact same `(op_i, op_j)` Cartesian subset.
#[inline]
fn canonical_pairwise_op_caps(
    len_i: usize,
    cid_i: P3dChainId,
    len_j: usize,
    cid_j: P3dChainId,
) -> (usize, usize) {
    const MAX_OUTER: usize = 8;
    const MAX_PAIR_BUDGET: usize = 64;
    if (len_i, cid_i) <= (len_j, cid_j) {
        let max_i = len_i.min(MAX_OUTER);
        let max_j = MAX_PAIR_BUDGET
            .checked_div(max_i)
            .map_or(0, |cap| len_j.min(cap));
        (max_i, max_j)
    } else {
        let max_j = len_j.min(MAX_OUTER);
        let max_i = MAX_PAIR_BUDGET
            .checked_div(max_j)
            .map_or(0, |cap| len_i.min(cap));
        (max_i, max_j)
    }
}

fn transform_ops_to_world_atoms<'a>(
    base_atoms: &'a [BackboneResidueAtoms],
    ops: &[RawAssemblyOp],
) -> Vec<Cow<'a, [BackboneResidueAtoms]>> {
    ops.iter()
        .map(|op| {
            if is_exact_identity_op(op) {
                Cow::Borrowed(base_atoms)
            } else {
                Cow::Owned(transform_backbone_atoms(base_atoms, op))
            }
        })
        .collect()
}

fn project_shared_entry_pairwise_interfaces(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    entry_id: u32,
    cid_i: P3dChainId,
    cid_j: P3dChainId,
    chain_i: &mut InterfaceChainProjection<'_>,
    chain_j: &mut InterfaceChainProjection<'_>,
) -> bool {
    let entry_ops = p3d.assembly_ops_for_entry(entry_id);
    let mut ops_i: Vec<RawAssemblyOp> = Vec::new();
    let mut ops_j: Vec<RawAssemblyOp> = Vec::new();
    for &op in entry_ops {
        if (op.flags & ASM_OP_BIOMT_ASSEMBLY1) == 0 || !op.is_valid_proper_se3() {
            continue;
        }
        if op.source_chain_id == cid_i.get() {
            ops_i.push(op);
        } else if op.source_chain_id == cid_j.get() {
            ops_j.push(op);
        }
    }
    if ops_i.is_empty() || ops_j.is_empty() {
        return false;
    }
    let (max_i, max_j) = canonical_pairwise_op_caps(ops_i.len(), cid_i, ops_j.len(), cid_j);
    let world_i = transform_ops_to_world_atoms(chain_i.atoms, &ops_i[..max_i]);
    let world_j = transform_ops_to_world_atoms(chain_j.atoms, &ops_j[..max_j]);
    for atoms_i in &world_i {
        for atoms_j in &world_j {
            let _ = project_interchain_3d_contact_pair(
                &mut InterfaceChainProjection {
                    atoms: atoms_i.as_ref(),
                    p3d_ctx: chain_i.p3d_ctx,
                    construct_residues: chain_i.construct_residues,
                    projection: chain_i.projection,
                    mask: chain_i.mask,
                    disulfide_mask: chain_i.disulfide_mask,
                },
                &mut InterfaceChainProjection {
                    atoms: atoms_j.as_ref(),
                    p3d_ctx: chain_j.p3d_ctx,
                    construct_residues: chain_j.construct_residues,
                    projection: chain_j.projection,
                    mask: chain_j.mask,
                    disulfide_mask: chain_j.disulfide_mask,
                },
            );
        }
    }
    true
}

fn mark_pairwise_interchain_3d_interfaces(
    parsed_chains: &[ParsedFastaChain],
    spines: &mut [PrecomputedChainSpine],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
) {
    for i in 0..spines.len() {
        for j in (i + 1)..spines.len() {
            let (left, right) = spines.split_at_mut(j);
            let sp_i = &mut left[i];
            let sp_j = &mut right[0];
            let (Some(p3d_i), Some(p3d_j), Some(proj_i), Some(proj_j)) = (
                sp_i.pre_resolved_3d.as_ref(),
                sp_j.pre_resolved_3d.as_ref(),
                sp_i.core.projection.as_ref(),
                sp_j.core.projection.as_ref(),
            ) else {
                continue;
            };
            let (Some((stem_i, chain_i)), Some((stem_j, chain_j))) = (
                p3d_i.pdb_entry_and_chain_id(),
                p3d_j.pdb_entry_and_chain_id(),
            ) else {
                continue;
            };
            if stem_i != stem_j || chain_i == chain_j {
                continue;
            }
            let mut iface_i = InterfaceChainProjection {
                atoms: &p3d_i.atoms0,
                p3d_ctx: p3d_i.as_ref(),
                construct_residues: &parsed_chains[i].residues,
                projection: proj_i,
                mask: &mut sp_i.quaternary_interface_mask,
                disulfide_mask: &mut sp_i.interchain_disulfide_mask,
            };
            let mut iface_j = InterfaceChainProjection {
                atoms: &p3d_j.atoms0,
                p3d_ctx: p3d_j.as_ref(),
                construct_residues: &parsed_chains[j].residues,
                projection: proj_j,
                mask: &mut sp_j.quaternary_interface_mask,
                disulfide_mask: &mut sp_j.interchain_disulfide_mask,
            };
            if let Some(p3d) = p3d_opt
                && let (Some((cid_i, meta_i)), Some((cid_j, meta_j))) = (
                    resolve_precomputed_p3d_cid_and_meta(p3d, p3d_i),
                    resolve_precomputed_p3d_cid_and_meta(p3d, p3d_j),
                )
                && (meta_i.has_assembly1_meta() || meta_j.has_assembly1_meta())
            {
                if !meta_i.in_assembly1() || !meta_j.in_assembly1() {
                    continue;
                }
                let eid_i = p3d.assembly_entry_id(cid_i);
                let eid_j = p3d.assembly_entry_id(cid_j);
                if let (Some(ei), Some(ej)) = (eid_i, eid_j)
                    && ei == ej
                    && project_shared_entry_pairwise_interfaces(
                        p3d,
                        ei,
                        cid_i,
                        cid_j,
                        &mut iface_i,
                        &mut iface_j,
                    )
                {
                    continue;
                }
                if !meta_i.ops_truncated()
                    && !meta_j.ops_truncated()
                    && (eid_i.is_some()
                        || eid_j.is_some()
                        || meta_i.assembly1_total_chains <= 1
                        || meta_j.assembly1_total_chains <= 1)
                {
                    continue;
                }
            }
            let _ = project_interchain_3d_contact_pair(&mut iface_i, &mut iface_j);
        }
    }
}
