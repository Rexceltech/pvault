//! Quaternary 3D Inter-Chain Interface & Disulfide Mask Projection (ASU & `SE(3)` Mates).

use crate::chain_eval::PrecomputedChainSpine;
use crate::chain_eval::frames::{
    ParentAnchoredTemplateTarget, PreparedChainState, ResolvedTemplateCatalog,
};
use crate::dto::{ConstructNoveltyStatus, SharedPdbAssemblyDto};
use crate::projection::AtomConstructProjection;
use crate::sibling_assembly::{
    MIN_QUATERNARY_CA_CONTACTS, QUATERNARY_CA_CONTACT_DIST_A, ResolvedAssemblyChain,
    SequenceEquivalencePartition, has_min_interchain_ca_contacts, transform_backbone_atoms,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::types::{
    ASM_OP_BIOMT_ASSEMBLY1, Construct, FrameMask, FrameMaskRef, ModelAtom, P3dChainId,
    RawAssemblyOp, RawChainAssemblyMeta, Residue,
};
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Cohesive inputs for Stage-5 solved-assembly template reconciliation & quaternary interface
/// masking (`INV-3`, `INV-W4C-CARGO-NORM-1`, `INV-W4C-TEMPLATE-CATALOG-3`, `INV-SEAM-5`,
/// `INV-PR1-TEMPLATE-AUTHORITY-1`).
pub(crate) struct AssemblyInterfaceMaskInput<'a> {
    pub(crate) prepared: &'a [PreparedChainState],
    pub(crate) novelty_status: ConstructNoveltyStatus,
    pub(crate) shared_pdb_assemblies: &'a [SharedPdbAssemblyDto],
    pub(crate) resolved_assembly_chains: &'a BTreeMap<(String, String), ResolvedAssemblyChain>,
    pub(crate) partition: &'a SequenceEquivalencePartition,
    pub(crate) per_chain_hits: &'a ChainStructuralHitCsr,
    pub(crate) template_catalog: Option<&'a ResolvedTemplateCatalog>,
    pub(crate) pass1_reuse_provenance: &'a [crate::search_seed::Stage1Pass1ReuseProvenance],
    pub(crate) parent_anchored_targets: &'a [Option<ParentAnchoredTemplateTarget>],
    pub(crate) novelty_core_spans: &'a [Option<pvault_core::types::ConstructSpan1>],
}

/// Borrowed coordinates, construct projection, and mutable interface + inter-chain disulfide masks
/// for one chain in a 3D contact pair (`INV-2`, `INV-3`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
///
/// Designed for reuse by both ASU chain pairs and virtual `SE(3)` biological-assembly mates.
struct InterfaceChainProjection<'a> {
    pub(crate) atoms: &'a [BackboneResidueAtoms],
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) projection: &'a AtomConstructProjection,
    pub(crate) mask: &'a mut FrameMask<Construct>,
    pub(crate) disulfide_mask: &'a mut FrameMask<Construct>,
}

impl InterfaceChainProjection<'_> {
    #[inline]
    fn with_atoms<'b>(
        &'b mut self,
        atoms: &'b [BackboneResidueAtoms],
    ) -> InterfaceChainProjection<'b> {
        InterfaceChainProjection {
            atoms,
            p3d_ctx: self.p3d_ctx,
            construct_residues: self.construct_residues,
            projection: self.projection,
            mask: self.mask,
            disulfide_mask: self.disulfide_mask,
        }
    }
}

struct PairMaskTarget<'a> {
    projection: &'a AtomConstructProjection,
    atom_len: usize,
    dst: &'a mut FrameMask<Construct>,
}

fn project_pair_atom_masks(
    a: &mut PairMaskTarget<'_>,
    b: &mut PairMaskTarget<'_>,
    mark: impl FnOnce(&mut [bool], &mut [bool]) -> bool,
) -> bool {
    if a.projection.is_identity && b.projection.is_identity {
        mark(a.dst.as_bool_mut_slice(), b.dst.as_bool_mut_slice())
    } else {
        let mut atom_a = vec![false; a.atom_len];
        let mut atom_b = vec![false; b.atom_len];
        if mark(&mut atom_a, &mut atom_b) {
            a.projection
                .project_atom_mask_to_construct(FrameMaskRef::<ModelAtom>::new(&atom_a), a.dst);
            b.projection
                .project_atom_mask_to_construct(FrameMaskRef::<ModelAtom>::new(&atom_b), b.dst);
            true
        } else {
            false
        }
    }
}

fn project_interchain_3d_disulfide_pair_premasked(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) -> bool {
    let res_a = chain_a.projection.build_overlaid_atom_residues_for_len(
        chain_a.p3d_ctx,
        chain_a.atoms.len(),
        chain_a.construct_residues,
    );
    let excl_a = chain_a
        .projection
        .unmapped_atom_exclude_mask(chain_a.atoms.len(), chain_a.construct_residues.len());
    let res_b = chain_b.projection.build_overlaid_atom_residues_for_len(
        chain_b.p3d_ctx,
        chain_b.atoms.len(),
        chain_b.construct_residues,
    );
    let excl_b = chain_b
        .projection
        .unmapped_atom_exclude_mask(chain_b.atoms.len(), chain_b.construct_residues.len());
    let in_a = pvault_3d::InterchainDisulfideChainInput {
        atoms: chain_a.atoms,
        residues: res_a.as_ref(),
        chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(
            chain_a.p3d_ctx,
        ),
        native_residues: (!chain_a.projection.is_identity)
            .then_some(chain_a.p3d_ctx.active_3d_residues()),
        exclude_mask: excl_a.as_deref(),
    };
    let in_b = pvault_3d::InterchainDisulfideChainInput {
        atoms: chain_b.atoms,
        residues: res_b.as_ref(),
        chi_frame: crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(
            chain_b.p3d_ctx,
        ),
        native_residues: (!chain_b.projection.is_identity)
            .then_some(chain_b.p3d_ctx.active_3d_residues()),
        exclude_mask: excl_b.as_deref(),
    };
    project_pair_atom_masks(
        &mut PairMaskTarget {
            projection: chain_a.projection,
            atom_len: chain_a.atoms.len(),
            dst: chain_a.disulfide_mask,
        },
        &mut PairMaskTarget {
            projection: chain_b.projection,
            atom_len: chain_b.atoms.len(),
            dst: chain_b.disulfide_mask,
        },
        |ss_a, ss_b| pvault_3d::mark_interchain_3d_disulfide_pair(&in_a, &in_b, ss_a, ss_b) > 0,
    )
}

fn project_interchain_3d_disulfide_pair(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) -> bool {
    let masked_a =
        pvault_3d::mask_low_plddt_backbone_atoms(chain_a.atoms, chain_a.p3d_ctx.quality_track());
    let masked_b =
        pvault_3d::mask_low_plddt_backbone_atoms(chain_b.atoms, chain_b.p3d_ctx.quality_track());
    project_interchain_3d_disulfide_pair_premasked(
        &mut chain_a.with_atoms(masked_a.as_ref()),
        &mut chain_b.with_atoms(masked_b.as_ref()),
    )
}

#[derive(Copy, Clone, Default)]
struct InterfacePairOutcome {
    has_contacts: bool,
    has_disulfide: bool,
}

/// Projects inter-chain 3D contacts (`pvault_3d::mark_interchain_3d_interface_pair`) and covalent
/// inter-chain disulfide bridges (`pvault_3d::mark_interchain_3d_disulfide_pair`) onto both
/// construct masks strictly when the pair passes the `>= 10` inter-chain $C_\alpha \le 8.0\text{ \AA}$
/// crystal-packing guard (`INV-2`, `INV-3`, `INV-D3-INTERCHAIN-DISULFIDE-1`,
/// `INV-PREDICTED-PARTNER-PLDDT-GUARD-2`).
fn project_interchain_3d_contact_pair(
    chain_a: &mut InterfaceChainProjection<'_>,
    chain_b: &mut InterfaceChainProjection<'_>,
) -> InterfacePairOutcome {
    let masked_a =
        pvault_3d::mask_low_plddt_backbone_atoms(chain_a.atoms, chain_a.p3d_ctx.quality_track());
    let masked_b =
        pvault_3d::mask_low_plddt_backbone_atoms(chain_b.atoms, chain_b.p3d_ctx.quality_track());
    let atoms_a = masked_a.as_ref();
    let atoms_b = masked_b.as_ref();
    if !has_min_interchain_ca_contacts(
        atoms_a,
        atoms_b,
        QUATERNARY_CA_CONTACT_DIST_A,
        MIN_QUATERNARY_CA_CONTACTS,
    ) {
        return InterfacePairOutcome::default();
    }
    let _ = project_pair_atom_masks(
        &mut PairMaskTarget {
            projection: chain_a.projection,
            atom_len: atoms_a.len(),
            dst: chain_a.mask,
        },
        &mut PairMaskTarget {
            projection: chain_b.projection,
            atom_len: atoms_b.len(),
            dst: chain_b.mask,
        },
        |mask_a, mask_b| {
            pvault_3d::mark_interchain_3d_interface_pair(atoms_a, mask_a, atoms_b, mask_b);
            true
        },
    );
    let has_disulfide = project_interchain_3d_disulfide_pair_premasked(
        &mut chain_a.with_atoms(atoms_a),
        &mut chain_b.with_atoms(atoms_b),
    );
    InterfacePairOutcome {
        has_contacts: true,
        has_disulfide,
    }
}

type AssemblyChainArg<'a> = (
    usize,
    &'a PrecomputedCluster3d,
    &'a AtomConstructProjection,
    &'a [BackboneResidueAtoms],
);

fn project_ordered_assembly_pair(
    prepared: &[PreparedChainState],
    spines: &mut [PrecomputedChainSpine],
    a: AssemblyChainArg<'_>,
    b: AssemblyChainArg<'_>,
    disulfide_only: bool,
) -> InterfacePairOutcome {
    let ((lo, p3d_lo, proj_lo, atoms_lo), (hi, p3d_hi, proj_hi, atoms_hi)) =
        if a.0 < b.0 { (a, b) } else { (b, a) };
    let (left, right) = spines.split_at_mut(hi);
    let mut ca = InterfaceChainProjection {
        atoms: atoms_lo,
        p3d_ctx: p3d_lo,
        construct_residues: &prepared[lo].eval_chain().residues,
        projection: proj_lo,
        mask: &mut left[lo].quaternary_interface_mask,
        disulfide_mask: &mut left[lo].interchain_disulfide_mask,
    };
    let mut cb = InterfaceChainProjection {
        atoms: atoms_hi,
        p3d_ctx: p3d_hi,
        construct_residues: &prepared[hi].eval_chain().residues,
        projection: proj_hi,
        mask: &mut right[0].quaternary_interface_mask,
        disulfide_mask: &mut right[0].interchain_disulfide_mask,
    };
    if disulfide_only {
        InterfacePairOutcome {
            has_contacts: false,
            has_disulfide: project_interchain_3d_disulfide_pair(&mut ca, &mut cb),
        }
    } else {
        project_interchain_3d_contact_pair(&mut ca, &mut cb)
    }
}

/// Hard per-subset and global decode ceilings for `mark_solved_assembly_interchain_3d_interfaces`
/// over the untruncated `shared_pdb_assemblies` list (`INV-W3C-SHARED-PDB-RANK-2`).
const MAX_INTERFACE_APPLIED_PER_SUBSET: usize = 2;
const MAX_PRIMARY_ATTEMPTS_PER_SUBSET: usize = 4;
const MAX_DISULFIDE_ONLY_DECODES_PER_SUBSET: usize = 4;
const MAX_TOTAL_INTERFACE_DECODE_ATTEMPTS: usize = 16;
/// SSOT verified co-complex minimum 1D identity (`80%`, `INV-W10-8`) shared with
/// `multimer::pairing_and_cofactors` and `multimer::complex_novelty`.
use crate::multimer::VERIFIED_COCOMPLEX_MIN_PCT_ID as HIGH_ID_INTERFACE_MIN_PCT;

#[derive(Copy, Clone, Default)]
struct SubsetInterfaceDecodeCounts {
    primary_applied: usize,
    primary_attempts: usize,
    disulfide_only_attempts: usize,
}

fn assembly_min_pct_id(asm: &SharedPdbAssemblyDto) -> u8 {
    asm.subunit_mappings
        .iter()
        .map(|m| m.pct_id_1d)
        .min()
        .unwrap_or(0)
}

fn assembly_min_and_sum_cov(asm: &SharedPdbAssemblyDto) -> (u8, u32) {
    let min_cov = asm
        .subunit_mappings
        .iter()
        .map(|m| m.cov_query)
        .min()
        .unwrap_or(0);
    let sum_cov: u32 = asm
        .subunit_mappings
        .iter()
        .map(|m| u32::from(m.cov_query))
        .sum();
    (min_cov, sum_cov)
}

fn assembly_is_eligible_multichain(asm: &SharedPdbAssemblyDto) -> bool {
    if asm.subunit_mappings.len() < 2 {
        return false;
    }
    let first_pdb_chain = &asm.subunit_mappings[0].pdb_chain;
    asm.subunit_mappings
        .iter()
        .any(|m| m.pdb_chain != *first_pdb_chain)
}

fn assembly_mapped_chains_have_unmarked_cys(
    asm: &SharedPdbAssemblyDto,
    prepared: &[PreparedChainState],
    spines: &[PrecomputedChainSpine],
) -> bool {
    asm.subunit_mappings.iter().any(|m| {
        let Some(q_idx) = m
            .query_chain_id
            .checked_sub(1)
            .and_then(|v| usize::try_from(v).ok())
        else {
            return false;
        };
        let (Some(p), Some(sp)) = (prepared.get(q_idx), spines.get(q_idx)) else {
            return false;
        };
        let ss_mask = sp.interchain_disulfide_mask.as_bool_slice();
        p.eval_chain()
            .residues
            .iter()
            .enumerate()
            .any(|(i, &r)| r == Residue::C && !ss_mask.get(i).copied().unwrap_or(false))
    })
}

/// Authority-preserving order over untruncated `shared_pdb_assemblies` (`INV-W3C-SHARED-PDB-RANK-2`):
/// 1. `matched_chains` DESC
/// 2. `min_id >= 80` DESC (exact/high-identity co-complexes strictly ahead of distant homologs)
/// 3. Within `min_id >= 80`: `min_cov_query` DESC -> `sum_cov_query` DESC -> upstream rank ASC
/// 4. Below `80%` ID: upstream `RankedSharedAssembly` rank ASC.
pub(crate) fn order_shared_assemblies_for_interface_projection(
    assemblies: &[SharedPdbAssemblyDto],
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..assemblies.len()).collect();
    order.sort_by(|&ia, &ib| {
        let a = &assemblies[ia];
        let b = &assemblies[ib];
        let high_a = assembly_min_pct_id(a) >= HIGH_ID_INTERFACE_MIN_PCT;
        let high_b = assembly_min_pct_id(b) >= HIGH_ID_INTERFACE_MIN_PCT;
        b.subunit_mappings
            .len()
            .cmp(&a.subunit_mappings.len())
            .then_with(|| high_b.cmp(&high_a))
            .then_with(|| {
                if high_a && high_b {
                    let (min_a, sum_a) = assembly_min_and_sum_cov(a);
                    let (min_b, sum_b) = assembly_min_and_sum_cov(b);
                    min_b
                        .cmp(&min_a)
                        .then_with(|| sum_b.cmp(&sum_a))
                        .then_with(|| ia.cmp(&ib))
                } else {
                    ia.cmp(&ib)
                }
            })
    });
    order
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn mark_solved_assembly_interchain_3d_interfaces(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
        covalent_edges: &mut Vec<(usize, usize)>,
    ) -> usize {
        if asm_input.prepared.len() < 2 || asm_input.shared_pdb_assemblies.is_empty() {
            return 0;
        }
        let order =
            order_shared_assemblies_for_interface_projection(asm_input.shared_pdb_assemblies);
        let mut subset_counts: BTreeMap<Vec<u32>, SubsetInterfaceDecodeCounts> = BTreeMap::new();
        let mut deferred_disulfide_only: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut total_decode_attempts = 0usize;

        // Pass A: Primary inter-chain contact & disulfide projection across every covered query-chain
        // subset before any subset's `disulfide_only` fallback can consume global decode budget.
        for idx in order {
            if total_decode_attempts >= MAX_TOTAL_INTERFACE_DECODE_ATTEMPTS {
                break;
            }
            let asm = &asm_input.shared_pdb_assemblies[idx];
            if !assembly_is_eligible_multichain(asm)
                || assembly_min_pct_id(asm) < HIGH_ID_INTERFACE_MIN_PCT
            {
                continue;
            }
            let subset = crate::multimer::assembly_covered_chain_subset(asm);
            let counts = subset_counts.entry(subset.clone()).or_default();
            if counts.primary_applied < MAX_INTERFACE_APPLIED_PER_SUBSET
                && counts.primary_attempts < MAX_PRIMARY_ATTEMPTS_PER_SUBSET
            {
                counts.primary_attempts += 1;
                total_decode_attempts += 1;
                if self.apply_solved_assembly_interfaces(
                    asm_input,
                    asm,
                    spines,
                    p3d_cache,
                    covalent_edges,
                    false,
                ) {
                    counts.primary_applied += 1;
                }
            } else if assembly_min_pct_id(asm) >= HIGH_ID_INTERFACE_MIN_PCT {
                deferred_disulfide_only.push((idx, subset));
            }
        }

        // Pass B: Bounded high-identity (`>= 80%`) `disulfide_only` hinge-Cys fallback strictly on
        // assemblies whose own mapped query chains still carry an unmarked Cys.
        for (idx, subset) in deferred_disulfide_only {
            if total_decode_attempts >= MAX_TOTAL_INTERFACE_DECODE_ATTEMPTS {
                break;
            }
            let counts = subset_counts.entry(subset).or_default();
            if counts.disulfide_only_attempts >= MAX_DISULFIDE_ONLY_DECODES_PER_SUBSET {
                continue;
            }
            let asm = &asm_input.shared_pdb_assemblies[idx];
            if !assembly_mapped_chains_have_unmarked_cys(asm, asm_input.prepared, spines) {
                continue;
            }
            counts.disulfide_only_attempts += 1;
            total_decode_attempts += 1;
            let _ = self.apply_solved_assembly_interfaces(
                asm_input,
                asm,
                spines,
                p3d_cache,
                covalent_edges,
                true,
            );
        }
        total_decode_attempts
    }

    fn apply_solved_assembly_interfaces(
        self,
        asm_input: &AssemblyInterfaceMaskInput<'_>,
        asm: &SharedPdbAssemblyDto,
        spines: &mut [PrecomputedChainSpine],
        p3d_cache: &mut BTreeMap<P3dChainId, std::sync::Arc<PrecomputedCluster3d>>,
        covalent_edges: &mut Vec<(usize, usize)>,
        disulfide_only: bool,
    ) -> bool {
        let mut entries: Vec<(
            usize,
            &str,
            ResolvedAssemblyChain,
            std::sync::Arc<PrecomputedCluster3d>,
            AtomConstructProjection,
        )> = Vec::with_capacity(asm.subunit_mappings.len());

        for mapping in &asm.subunit_mappings {
            let Some(q_idx) = mapping
                .query_chain_id
                .checked_sub(1)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            if q_idx >= asm_input.prepared.len() || q_idx >= spines.len() {
                continue;
            }
            let Some(&resolved) = asm_input
                .resolved_assembly_chains
                .get(&(asm.pdb_id.clone(), mapping.pdb_chain.clone()))
            else {
                continue;
            };
            let Some(p3d_arc) = self.load_cached_valid_p3d_arc(resolved.source_cid, p3d_cache)
            else {
                continue;
            };
            let proj = AtomConstructProjection::build(
                &p3d_arc,
                &asm_input.prepared[q_idx].eval_chain().residues,
            );
            entries.push((q_idx, mapping.pdb_chain.as_str(), resolved, p3d_arc, proj));
        }

        let entry_atoms: Vec<Cow<'_, [BackboneResidueAtoms]>> = entries
            .iter()
            .map(|(_, _, resolved, p3d_arc, _)| match resolved.se3_op {
                Some(op) => Cow::Owned(transform_backbone_atoms(&p3d_arc.atoms0, &op)),
                None => Cow::Borrowed(p3d_arc.atoms0.as_slice()),
            })
            .collect();

        let mut any_contact = false;
        for a in 0..entries.len() {
            for b in (a + 1)..entries.len() {
                let (ci, chain_i, _, ref p3d_i, ref proj_i) = entries[a];
                let (cj, chain_j, _, ref p3d_j, ref proj_j) = entries[b];
                if ci == cj || chain_i == chain_j {
                    continue;
                }
                spines[ci].has_shared_3d_co_complex = true;
                spines[cj].has_shared_3d_co_complex = true;
                let pair_out = project_ordered_assembly_pair(
                    asm_input.prepared,
                    spines,
                    (ci, p3d_i, proj_i, entry_atoms[a].as_ref()),
                    (cj, p3d_j, proj_j, entry_atoms[b].as_ref()),
                    disulfide_only,
                );
                if pair_out.has_contacts {
                    any_contact = true;
                }
                if pair_out.has_disulfide {
                    covalent_edges.push((ci.min(cj), ci.max(cj)));
                }
            }
        }
        any_contact
    }
}

#[inline]
fn or_bool_slice_window(dst: &mut [bool], src: &[bool]) -> bool {
    let mut any = false;
    for (d, &s) in dst.iter_mut().zip(src) {
        if s {
            *d = true;
            any = true;
        }
    }
    any
}

#[inline]
fn collect_mask_window(dst: &mut [bool], src: &[bool], start0: usize, len: usize) -> bool {
    let end0 = start0.saturating_add(len).min(src.len());
    src.get(start0..end0)
        .is_some_and(|win| or_bool_slice_window(dst, win))
}

#[inline]
fn scatter_mask_window(dst: &mut [bool], src: &[bool], start0: usize, len: usize) {
    let end0 = start0.saturating_add(len).min(dst.len());
    if let Some(win) = dst.get_mut(start0..end0) {
        let _ = or_bool_slice_window(win, src);
    }
}

/// Unconditionally unions quaternary interface masks, inter-chain disulfide masks, and
/// `has_shared_3d_co_complex` across EVERY member of every multi-copy equivalence class in
/// `partition` (`INV-SEAM-5`, `INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`, `RW-13`), aligning
/// heterotagged chains strictly in cargo coordinates (`eval_idx = cargo_offset_in_eval + met_delta + k`)
/// so identical-length classes preserve `Met1` symmetry while mixed 1-aa `Met1`-delta classes
/// propagate interface and disulfide masks without ±1 coordinate drift.
pub(super) fn propagate_homotypic_partial_template_masks(
    prepared: &[PreparedChainState],
    partition: &SequenceEquivalencePartition,
    spines: &mut [PrecomputedChainSpine],
) {
    for class in partition.classes() {
        let members: Vec<usize> = class
            .member_indices
            .iter()
            .copied()
            .filter(|&i| i < spines.len() && i < prepared.len() && prepared[i].is_valid_protein())
            .collect();
        if members.len() < 2 {
            continue;
        }
        if members.iter().any(|&m| spines[m].has_shared_3d_co_complex) {
            for &m in &members {
                spines[m].has_shared_3d_co_complex = true;
            }
        }
        let common_cargo_len = members
            .iter()
            .map(|&m| prepared[m].cargo_chain().residues.len())
            .min()
            .unwrap_or(0);
        if common_cargo_len == 0 {
            continue;
        }
        let member_starts: Vec<(usize, usize)> = members
            .iter()
            .filter_map(|&m| {
                let (_, valid) = prepared[m].as_valid()?;
                let met_delta = valid
                    .cargo_chain
                    .residues
                    .len()
                    .saturating_sub(common_cargo_len);
                Some((
                    m,
                    usize::from(valid.cargo_offset_in_eval).saturating_add(met_delta),
                ))
            })
            .collect();
        let mut union_mask = vec![false; common_cargo_len];
        let mut union_ss_mask = vec![false; common_cargo_len];
        let mut any_set = false;
        for &(m, start0) in &member_starts {
            any_set |= collect_mask_window(
                &mut union_mask,
                spines[m].quaternary_interface_mask.as_bool_slice(),
                start0,
                common_cargo_len,
            );
            any_set |= collect_mask_window(
                &mut union_ss_mask,
                spines[m].interchain_disulfide_mask.as_bool_slice(),
                start0,
                common_cargo_len,
            );
        }
        if !any_set {
            continue;
        }
        for &(m, start0) in &member_starts {
            scatter_mask_window(
                spines[m].quaternary_interface_mask.as_bool_mut_slice(),
                &union_mask,
                start0,
                common_cargo_len,
            );
            scatter_mask_window(
                spines[m].interchain_disulfide_mask.as_bool_mut_slice(),
                &union_ss_mask,
                start0,
                common_cargo_len,
            );
        }
    }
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
            if op.is_exact_identity() {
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
) -> Option<bool> {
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
        return None;
    }
    let (max_i, max_j) = canonical_pairwise_op_caps(ops_i.len(), cid_i, ops_j.len(), cid_j);
    let world_i = transform_ops_to_world_atoms(chain_i.atoms, &ops_i[..max_i]);
    let world_j = transform_ops_to_world_atoms(chain_j.atoms, &ops_j[..max_j]);
    let mut any_disulfide = false;
    for atoms_i in &world_i {
        for atoms_j in &world_j {
            any_disulfide |= project_interchain_3d_contact_pair(
                &mut chain_i.with_atoms(atoms_i.as_ref()),
                &mut chain_j.with_atoms(atoms_j.as_ref()),
            )
            .has_disulfide;
        }
    }
    Some(any_disulfide)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SharedComplexPairKind {
    SameFrameInlineBundle,
    SharedPdbStem,
}

fn classify_shared_complex_pair(
    p3d_i: &PrecomputedCluster3d,
    p3d_j: &PrecomputedCluster3d,
) -> Option<SharedComplexPairKind> {
    if let (Some(bi), Some(bj)) = (p3d_i.same_frame_bundle(), p3d_j.same_frame_bundle())
        && bi.bundle_id == bj.bundle_id
        && bi.chain_label != bj.chain_label
    {
        return Some(SharedComplexPairKind::SameFrameInlineBundle);
    }
    if let (Some((stem_i, chain_i)), Some((stem_j, chain_j))) = (
        p3d_i.pdb_entry_and_chain_id(),
        p3d_j.pdb_entry_and_chain_id(),
    ) && stem_i == stem_j
        && chain_i != chain_j
    {
        return Some(SharedComplexPairKind::SharedPdbStem);
    }
    None
}

pub(super) fn mark_pairwise_interchain_3d_interfaces(
    prepared: &[PreparedChainState],
    spines: &mut [PrecomputedChainSpine],
    p3d_opt: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    covalent_edges: &mut Vec<(usize, usize)>,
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
            let Some(pair_kind) = classify_shared_complex_pair(p3d_i, p3d_j) else {
                continue;
            };
            let mut iface_i = InterfaceChainProjection {
                atoms: &p3d_i.atoms0,
                p3d_ctx: p3d_i.as_ref(),
                construct_residues: &prepared[i].eval_chain().residues,
                projection: proj_i,
                mask: &mut sp_i.quaternary_interface_mask,
                disulfide_mask: &mut sp_i.interchain_disulfide_mask,
            };
            let mut iface_j = InterfaceChainProjection {
                atoms: &p3d_j.atoms0,
                p3d_ctx: p3d_j.as_ref(),
                construct_residues: &prepared[j].eval_chain().residues,
                projection: proj_j,
                mask: &mut sp_j.quaternary_interface_mask,
                disulfide_mask: &mut sp_j.interchain_disulfide_mask,
            };
            if pair_kind == SharedComplexPairKind::SharedPdbStem
                && p3d_i.p3d_chain_id().is_some()
                && p3d_j.p3d_chain_id().is_some()
                && let Some(p3d) = p3d_opt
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
                    && let Some(has_disulfide) = project_shared_entry_pairwise_interfaces(
                        p3d,
                        ei,
                        cid_i,
                        cid_j,
                        &mut iface_i,
                        &mut iface_j,
                    )
                {
                    sp_i.has_shared_3d_co_complex = true;
                    sp_j.has_shared_3d_co_complex = true;
                    if has_disulfide {
                        covalent_edges.push((i, j));
                    }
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
            sp_i.has_shared_3d_co_complex = true;
            sp_j.has_shared_3d_co_complex = true;
            if project_interchain_3d_contact_pair(&mut iface_i, &mut iface_j).has_disulfide {
                covalent_edges.push((i, j));
            }
        }
    }
}
