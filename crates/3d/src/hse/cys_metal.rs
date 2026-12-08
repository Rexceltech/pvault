//! 3D Cysteine Disulfide Pairing (`INV-CYS-DISULFIDE-EXPOSED-3D-1`, `INV-3D-DISULFIDE-VECTOR-GEOM-1`,
//! `INV-A2-1`, `INV-A2-2`) and `{Cys, His}` Donor-Shell Trilateration / Disjoint Metal Coordination
//! Clique Detection (`INV-WAVE3-METAL-COORD-3D-1`, `INV-WAVE4-CORE-ANCHOR-UNION-1`, `INV-A2-3`, `INV-A2-4`).

pub(super) use super::cys_matching_and_sasa::evaluate_disulfide_pair_candidate;
use super::cys_matching_and_sasa::{
    CYS_EXPOSED_BACKBONE_CB_CONTACTS_55A_MAX, CYS_EXPOSED_SG_SASA_MIN_A2, DisulfideCandidateEdge,
    compute_cys_sg_sasa_a2, count_backbone_cb_contacts_55a, disulfide_candidate_cost_milli_a,
    solve_optimal_disulfide_matching,
};
use super::cys_metal_solver::{
    LigandDonorAtoms, MetalCliqueCommitState, MetalLigandNode, build_ligand_adjacency_csr,
    detect_metal_cliques_3, detect_metal_cliques_4,
};
use super::dto::{
    ApoMetalTrilaterationMode, CysRedoxState, DisulfideCysPairDto, ExposedFreeCysDto,
    HseCoordinateMode, HseSapInput, MAX_REPORTED_CYS_AUDIT_ENTRIES, SURFACE_LIABILITY_HSE_UP_MAX,
};
use serde::{Deserialize, Serialize};

/// Extended reconstructed $S_\gamma - S_\gamma$ ceiling (`2.95 Å`) for Pass-2 convergent $C_\alpha/C_\beta$
/// disulfide recovery when 8-bit quantized `NeRF` sidechains slightly overshoot [`DISULFIDE_SG_MAX_A`]
/// (strictly below free-thiol `VdW` contact `>= 3.20 Å` and $\text{Zn}^{2+}$ thiolate `~3.84 Å`, `INV-T1-1`).
pub const DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A: f32 = 2.95;

/// Closed 3-variant evidence provenance ADT for a 3D disulfide pair candidate (`1 byte`, niche, `INV-T1-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisulfideEvidenceKind {
    SgHeavyAtomVerified = 1,
    CbConvergentQuantizedSgFallback = 2,
    CbConvergentNoSg = 3,
}

const _: () = assert!(core::mem::size_of::<DisulfideEvidenceKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideEvidenceKind>>() == 1);

/// Named geometric evaluation of a 3D cysteine disulfide pair candidate (`INV-T1-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DisulfideCandidateGeom {
    pub rank_dist_a: f32,
    pub cb_dist_a: f32,
    pub ca_dist_a: f32,
    pub sg_dist_a: Option<f32>,
    pub evidence: DisulfideEvidenceKind,
}
use super::exposure::{ResidueHseFrame, compute_outward_sidechain_unit_vector};
use super::holo_metal::apply_motif_metal_ligand_mask;
use super::is_mask_set;
use super::thiolate_cluster::{
    ThiolateClusterCommit, run_dense_metallothionein_thiolate_cage_step,
};
use crate::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, dot, has_peptide_bond_continuity, sub,
};
use crate::sidechain::{
    HisDonorAtoms, frame_has_authentic_sidechain_chis, try_reconstruct_cys_sg_from_frame,
    try_reconstruct_his_nd1_ne2_from_frame,
};
use crate::state3di::{CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb, resolve_residue_cb};
use pvault_core::types::{
    ModelAtom, ModelAtomPos1, ModelAtomSpan1, PolymerGapRun, Residue,
    canonicalize_polymer_gap_runs, has_gap_run_at_slice, polymer_sep_slice,
};

pub(super) struct CysAuditOutcome {
    pub(super) per_residue_state: Vec<Option<CysRedoxState>>,
    pub(super) disulfide_pairs: Vec<DisulfideCysPairDto<ModelAtom>>,
    pub(super) disulfide_pairs_total_count: u16,
    pub(super) interchain_disulfide_cysteines_count: u16,
    pub(super) exposed_free_cysteines: Vec<ExposedFreeCysDto<ModelAtom>>,
    pub(super) exposed_free_cysteines_total_count: u16,
    pub(super) buried_free_cysteines_count: u16,
    pub(super) metal_coordinated_cysteines_count: u16,
    pub(super) metal_coordinated_residues: Vec<ModelAtomPos1>,
}

impl CysAuditOutcome {
    fn empty_with_states(per_residue_state: Vec<Option<CysRedoxState>>) -> Self {
        Self {
            per_residue_state,
            disulfide_pairs: Vec::new(),
            disulfide_pairs_total_count: 0,
            interchain_disulfide_cysteines_count: 0,
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: 0,
            metal_coordinated_residues: Vec::new(),
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct IndexedCys {
    pub(super) atom_idx: usize,
    pub(super) sg: Option<[f32; 3]>,
}

#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum DisulfidePairingPass {
    /// Pair cysteines carrying authentic reconstructed `SG` heavy-atom coordinates (`SgHeavyAtomVerified`
    /// and symmetric quantized-NeRF `CbConvergentQuantizedSgFallback`, `INV-A2-1`, `INV-A2-2`).
    SgBacked = 1,
    /// Pair any remaining unassigned cysteines (including `Cβ`-fallback when `chi_slab` is absent).
    AllRemaining = 2,
}

const _: () = assert!(core::mem::size_of::<DisulfidePairingPass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfidePairingPass>>() == 1);

#[inline]
fn valid_chi_frame_for_input<'a>(input: &HseSapInput<'a>) -> Option<&'a AnchoredTorsionFrame> {
    input
        .chi_frame
        .filter(|f| frame_has_authentic_sidechain_chis(f, input.atoms.len()))
}

#[inline]
fn is_native_residue_at(input: &HseSapInput<'_>, idx: usize, expected: Residue) -> bool {
    input
        .native_residues
        .is_none_or(|native| native.get(idx).copied() == Some(expected))
}

#[inline]
fn resolve_cys_sg_at(
    input: &HseSapInput<'_>,
    chi_frame: Option<&AnchoredTorsionFrame>,
    idx: usize,
) -> Option<[f32; 3]> {
    let frame = chi_frame?;
    if !is_native_residue_at(input, idx, Residue::C) {
        return None;
    }
    try_reconstruct_cys_sg_from_frame(&input.atoms[idx], frame, input.atoms.len(), idx)
}

#[inline]
fn resolve_his_donors_at(
    input: &HseSapInput<'_>,
    chi_frame: Option<&AnchoredTorsionFrame>,
    idx: usize,
) -> Option<HisDonorAtoms> {
    let frame = chi_frame?;
    if !is_native_residue_at(input, idx, Residue::H) {
        return None;
    }
    try_reconstruct_his_nd1_ne2_from_frame(&input.atoms[idx], frame, input.atoms.len(), idx)
}

#[inline]
pub(super) fn effective_cys_metal_sep(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    lo: usize,
    hi: usize,
) -> usize {
    let sep = polymer_sep_slice(gap_runs, lo, hi);
    if lo + 1 == hi
        && !has_gap_run_at_slice(gap_runs, hi)
        && !has_peptide_bond_continuity(&atoms[lo], &atoms[hi])
    {
        7
    } else {
        sep
    }
}

struct DisulfidePairAccum<'a> {
    per_residue_state: &'a mut [Option<CysRedoxState>],
    disulfide_pairs: &'a mut Vec<DisulfideCysPairDto<ModelAtom>>,
    disulfide_pairs_total_count: &'a mut u16,
    max_reported: usize,
    coord_mode: HseCoordinateMode<'a>,
    register_untrusted_mask: Option<&'a [bool]>,
}

fn pair_disulfide_cysteines_pass(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    cys_entries: &[IndexedCys],
    pass: DisulfidePairingPass,
    accum: &mut DisulfidePairAccum<'_>,
) {
    let mut candidates: Vec<DisulfideCandidateEdge> = Vec::new();
    for (idx_a, &a) in cys_entries.iter().enumerate() {
        if accum.per_residue_state[a.atom_idx].is_some()
            || is_mask_set(accum.register_untrusted_mask, a.atom_idx)
            || (pass == DisulfidePairingPass::SgBacked && a.sg.is_none())
        {
            continue;
        }
        for &b in cys_entries.iter().skip(idx_a + 1) {
            if accum.per_residue_state[b.atom_idx].is_some()
                || is_mask_set(accum.register_untrusted_mask, b.atom_idx)
                || (pass == DisulfidePairingPass::SgBacked && b.sg.is_none())
            {
                continue;
            }
            if let Some(geom) = evaluate_disulfide_pair_candidate(atoms, gap_runs, a, b) {
                if pass == DisulfidePairingPass::SgBacked
                    && !matches!(
                        geom.evidence,
                        DisulfideEvidenceKind::SgHeavyAtomVerified
                            | DisulfideEvidenceKind::CbConvergentQuantizedSgFallback
                    )
                {
                    continue;
                }
                let (atom_i, atom_j) = if a.atom_idx <= b.atom_idx {
                    (a.atom_idx, b.atom_idx)
                } else {
                    (b.atom_idx, a.atom_idx)
                };
                candidates.push(DisulfideCandidateEdge {
                    atom_i,
                    atom_j,
                    cost_milli_a: disulfide_candidate_cost_milli_a(geom),
                    geom,
                });
            }
        }
    }

    for edge in solve_optimal_disulfide_matching(&candidates) {
        let (i, j, geom) = (edge.atom_i, edge.atom_j, edge.geom);
        if accum.per_residue_state[i].is_none() && accum.per_residue_state[j].is_none() {
            accum.per_residue_state[i] = Some(CysRedoxState::DisulfideBridged);
            accum.per_residue_state[j] = Some(CysRedoxState::DisulfideBridged);
            *accum.disulfide_pairs_total_count =
                accum.disulfide_pairs_total_count.saturating_add(1);
            if accum.disulfide_pairs.len() < accum.max_reported
                && let (Some(res_i_1based), Some(res_j_1based)) = (
                    accum.coord_mode.atom_to_pos1_opt(gap_runs, atoms.len(), i),
                    accum.coord_mode.atom_to_pos1_opt(gap_runs, atoms.len(), j),
                )
            {
                accum.disulfide_pairs.push(DisulfideCysPairDto {
                    res_i_1based,
                    res_j_1based,
                    cb_distance_a: (geom.cb_dist_a * 100.0).round() / 100.0,
                    ca_distance_a: (geom.ca_dist_a * 100.0).round() / 100.0,
                });
            }
        }
    }
}

struct MetalCliqueDetectCtx<'a> {
    input: &'a HseSapInput<'a>,
    frames: Option<&'a [ResidueHseFrame]>,
    seq: &'a [Residue],
    chi_frame: Option<&'a AnchoredTorsionFrame>,
    step1_reserved_atoms: &'a [usize],
}

fn build_ligand_donor_atoms(
    ctx: &MetalCliqueDetectCtx<'_>,
    idx: usize,
    is_cys: bool,
    cb: [f32; 3],
) -> LigandDonorAtoms {
    if is_cys {
        if let Some(sg) = resolve_cys_sg_at(ctx.input, ctx.chi_frame, idx) {
            let sg_to_cb = sub(cb, sg);
            let sq = dot(sg_to_cb, sg_to_cb);
            if sq.is_finite() && sq > 1e-6 {
                let inv = 1.0 / sq.sqrt();
                return LigandDonorAtoms::CysWithSg {
                    sg,
                    sg_to_cb_unit: [sg_to_cb[0] * inv, sg_to_cb[1] * inv, sg_to_cb[2] * inv],
                };
            }
        }
        LigandDonorAtoms::CysBackboneOnly
    } else if let Some(his) = resolve_his_donors_at(ctx.input, ctx.chi_frame, idx) {
        LigandDonorAtoms::HisWithImidazole(his)
    } else {
        LigandDonorAtoms::HisBackboneOnly
    }
}

fn collect_metal_ligand_nodes(
    ctx: &MetalCliqueDetectCtx<'_>,
    per_residue_state: &[Option<CysRedoxState>],
) -> Vec<MetalLigandNode> {
    let len = ctx
        .input
        .atoms
        .len()
        .min(ctx.seq.len())
        .min(per_residue_state.len())
        .min(ctx.frames.map_or(usize::MAX, <[ResidueHseFrame]>::len));
    let msa_gate = ctx.input.msa_metal_ligand_conservation;
    (0..len)
        .filter(|&i| {
            let is_cys = ctx.seq[i] == Residue::C;
            let is_his = ctx.seq[i] == Residue::H;
            if !is_cys && !is_his {
                return false;
            }
            if !ctx.input.includes_atom(i)
                || is_mask_set(ctx.input.excised_atom_mask, i)
                || ctx
                    .input
                    .quality_track
                    .is_predicted_below_plddt_at(i, ctx.input.min_predicted_plddt)
            {
                return false;
            }
            // Exclude every Step-1 reserved ligand (both Cys and His) and every DisulfideBridged Cys.
            if ctx.step1_reserved_atoms.binary_search(&i).is_ok() {
                return false;
            }
            if is_cys
                && (per_residue_state[i].is_some()
                    || is_mask_set(ctx.input.disulfide_register_untrusted_mask, i))
            {
                return false;
            }
            msa_gate.is_none_or(|cons| cons.accepts_geometry3d_ligand(i))
        })
        .map(|i| {
            let is_cys = ctx.seq[i] == Residue::C;
            let cb = resolve_residue_cb(&ctx.input.atoms[i]);
            let donors = build_ligand_donor_atoms(ctx, i, is_cys, cb);
            MetalLigandNode {
                seq_idx: i,
                is_cys,
                ca: ctx.input.atoms[i].ca,
                cb,
                unit_dir: ctx.frames.map_or_else(
                    || compute_outward_sidechain_unit_vector(ctx.input.atoms, i),
                    |fs| fs[i].unit_dir,
                ),
                donors,
            }
        })
        .collect()
}

fn collect_indexed_cysteines(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    len: usize,
    chi_frame: Option<&AnchoredTorsionFrame>,
) -> Vec<IndexedCys> {
    (0..len)
        .filter(|&i| {
            seq[i] == Residue::C
                && input.includes_atom(i)
                && !is_mask_set(input.excised_atom_mask, i)
                && !input
                    .quality_track
                    .is_predicted_below_plddt_at(i, input.min_predicted_plddt)
        })
        .map(|i| IndexedCys {
            atom_idx: i,
            sg: resolve_cys_sg_at(input, chi_frame, i),
        })
        .collect()
}

struct PipelineOutcome {
    disulfide_pairs: Vec<DisulfideCysPairDto<ModelAtom>>,
    disulfide_pairs_total_count: u16,
    interchain_disulfide_cysteines_count: u16,
    metal_cys_count: u16,
    metal_coordinated_atoms: Vec<usize>,
    clique_spans_1based: Vec<ModelAtomSpan1>,
}

fn run_apo_metal_cliques_and_remaining_disulfides<F>(
    ctx: &MetalCliqueDetectCtx<'_>,
    per_residue_state: &mut [Option<CysRedoxState>],
    commit_atoms: &mut Vec<usize>,
    clique_spans_1based: &mut Vec<ModelAtomSpan1>,
    clique_cys_count: &mut u16,
    mut run_disulfide_pass: F,
) where
    F: FnMut(DisulfidePairingPass, &mut [Option<CysRedoxState>]),
{
    let suppress_speculative_3_ligand = ctx.input.apo_metal_trilateration_mode
        == ApoMetalTrilaterationMode::DisabledExperimentalHolo;
    let nodes = collect_metal_ligand_nodes(ctx, per_residue_state);
    if nodes.len() >= 3 {
        let csr = build_ligand_adjacency_csr(&nodes);
        let mut assigned = vec![false; nodes.len()];
        let mut commit_4 = MetalCliqueCommitState {
            nodes: &nodes,
            assigned: &mut assigned,
            per_residue_state,
            coordinated_atom_indices: commit_atoms,
            clique_spans_1based,
            metal_cys_count: clique_cys_count,
        };
        detect_metal_cliques_4(
            ctx.input.atoms,
            ctx.input.polymer_gap_runs,
            &csr,
            &mut commit_4,
        );
        run_disulfide_pass(DisulfidePairingPass::AllRemaining, per_residue_state);
        if !suppress_speculative_3_ligand {
            let mut commit_3 = MetalCliqueCommitState {
                nodes: &nodes,
                assigned: &mut assigned,
                per_residue_state,
                coordinated_atom_indices: commit_atoms,
                clique_spans_1based,
                metal_cys_count: clique_cys_count,
            };
            detect_metal_cliques_3(
                ctx.input.atoms,
                ctx.input.polymer_gap_runs,
                &csr,
                &mut commit_3,
            );
        }
    } else {
        run_disulfide_pass(DisulfidePairingPass::AllRemaining, per_residue_state);
    }
}

/// Unified Step 1a (verified inter-chain disulfides) -> Step 1b (holo/motif metal ligands) ->
/// Step 2a (`SG`-verified disulfides) -> Step 3a (4-ligand metal cliques) -> Step 2b ($C_\beta$-fallback
/// disulfides) -> Step 3b (3-ligand metal cliques) -> Step 3c (3D multi-knuckle metal-thiolate
/// clusters) -> Step 3d (polynuclear metallothionein thiolate cages) pipeline shared by both
/// [`audit_3d_cysteines`] and [`detect_3d_metal_and_disulfide_anchor_spans_with_input`]
/// (`INV-A2-1`..`INV-A2-4`, `INV-D3-INTERCHAIN-DISULFIDE-1`, `INV-S1B-3`, `INV-S3B-COFACTOR-STEREOCHEM-2`).
fn run_disulfide_and_metal_pipeline(
    input: &HseSapInput<'_>,
    frames: Option<&[ResidueHseFrame]>,
    seq: &[Residue],
    chi_frame: Option<&AnchoredTorsionFrame>,
    cys_entries: &[IndexedCys],
    per_residue_state: &mut [Option<CysRedoxState>],
    max_reported_disulfides: usize,
) -> PipelineOutcome {
    let mut interchain_disulfide_cysteines_count = 0u16;
    if let Some(ic_mask) = input.interchain_disulfide_mask {
        for entry in cys_entries {
            let idx = entry.atom_idx;
            if per_residue_state[idx].is_none() && ic_mask.get(idx).copied().unwrap_or(false) {
                per_residue_state[idx] = Some(CysRedoxState::DisulfideBridged);
                interchain_disulfide_cysteines_count =
                    interchain_disulfide_cysteines_count.saturating_add(1);
            }
        }
    }

    let mut metal_cys_count = 0u16;
    let mut metal_coordinated_atoms = Vec::new();
    apply_motif_metal_ligand_mask(
        input,
        seq,
        per_residue_state,
        &mut metal_cys_count,
        &mut metal_coordinated_atoms,
    );
    if cys_entries.is_empty() {
        return PipelineOutcome {
            disulfide_pairs: Vec::new(),
            disulfide_pairs_total_count: 0,
            interchain_disulfide_cysteines_count: 0,
            metal_cys_count,
            metal_coordinated_atoms,
            clique_spans_1based: Vec::new(),
        };
    }

    let mut disulfide_pairs = Vec::new();
    let mut disulfide_pairs_total_count = 0u16;
    let mut run_disulfide_pass =
        |pass: DisulfidePairingPass, states: &mut [Option<CysRedoxState>]| {
            pair_disulfide_cysteines_pass(
                input.atoms,
                input.polymer_gap_runs,
                cys_entries,
                pass,
                &mut DisulfidePairAccum {
                    per_residue_state: states,
                    disulfide_pairs: &mut disulfide_pairs,
                    disulfide_pairs_total_count: &mut disulfide_pairs_total_count,
                    max_reported: max_reported_disulfides,
                    coord_mode: input.coord_mode,
                    register_untrusted_mask: input.disulfide_register_untrusted_mask,
                },
            );
        };

    run_disulfide_pass(DisulfidePairingPass::SgBacked, per_residue_state);

    let mut clique_spans_1based = Vec::new();
    let mut clique_atoms = Vec::new();
    let mut clique_cys_count = 0u16;

    // Canonical INV-A2-1 ordering preserved across both Enabled and DisabledExperimentalHolo:
    // Step 3a (high-specificity 4-ligand cliques on unmasked cysteines) -> Step 2b (Cbeta-fallback
    // disulfides) -> [Step 3b speculative 3-ligand cliques, suppressed under DisabledExperimentalHolo]
    // -> Step 3c/3d (dense metallothionein thiolate cages on unmasked cysteines).
    let ctx = MetalCliqueDetectCtx {
        input,
        frames,
        seq,
        chi_frame,
        step1_reserved_atoms: &metal_coordinated_atoms,
    };
    run_apo_metal_cliques_and_remaining_disulfides(
        &ctx,
        per_residue_state,
        &mut clique_atoms,
        &mut clique_spans_1based,
        &mut clique_cys_count,
        run_disulfide_pass,
    );
    let mut thiolate_commit = ThiolateClusterCommit {
        per_residue_state,
        metal_coordinated_atoms: &mut clique_atoms,
        clique_spans_1based: &mut clique_spans_1based,
        metal_cys_count: &mut clique_cys_count,
    };
    run_dense_metallothionein_thiolate_cage_step(input, seq, cys_entries, &mut thiolate_commit);

    metal_cys_count = metal_cys_count.saturating_add(clique_cys_count);
    metal_coordinated_atoms.extend(clique_atoms);
    metal_coordinated_atoms.sort_unstable();
    metal_coordinated_atoms.dedup();
    PipelineOutcome {
        disulfide_pairs,
        disulfide_pairs_total_count,
        interchain_disulfide_cysteines_count,
        metal_cys_count,
        metal_coordinated_atoms,
        clique_spans_1based,
    }
}

/// Computes a chain-wide 0-based boolean mask of cysteines participating in verified covalent
/// $S_\gamma\text{–}S_\gamma$ disulfide bonds ($d(S_\gamma, S_\gamma) \in [1.40, 2.55]\text{ \AA}$,
/// respecting `native_residues` and excluding verified `holo_exclude_mask` metal ligands, `INV-A2-1`).
///
/// Returns an all-`false` mask when `input.chi_frame` lacks authentic sidechain $\chi$ angles.
#[must_use]
pub fn detect_covalent_sg_disulfide_cys_mask(
    input: &HseSapInput<'_>,
    holo_exclude_mask: Option<&[bool]>,
) -> Vec<bool> {
    let Some(seq) = input.residues else {
        return Vec::new();
    };
    let len = input.atoms.len().min(seq.len());
    let mut mask = vec![false; input.atoms.len()];
    if len == 0 {
        return mask;
    }
    let Some(chi_frame) = valid_chi_frame_for_input(input) else {
        return mask;
    };
    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, len);
    let gap_runs = canon_gaps.as_ref();
    let sg_cys: Vec<IndexedCys> = (0..len)
        .filter(|&i| {
            seq[i] == Residue::C
                && input.includes_atom(i)
                && !is_mask_set(input.excised_atom_mask, i)
                && !input
                    .quality_track
                    .is_predicted_below_plddt_at(i, input.min_predicted_plddt)
                && !is_mask_set(input.disulfide_register_untrusted_mask, i)
                && !is_mask_set(holo_exclude_mask, i)
        })
        .filter_map(|i| {
            let sg = resolve_cys_sg_at(input, Some(chi_frame), i)?;
            Some(IndexedCys {
                atom_idx: i,
                sg: Some(sg),
            })
        })
        .collect();
    if sg_cys.len() < 2 {
        return mask;
    }
    let mut candidates: Vec<DisulfideCandidateEdge> = Vec::new();
    for (idx_a, &a) in sg_cys.iter().enumerate() {
        for &b in sg_cys.iter().skip(idx_a + 1) {
            if let Some(geom) = evaluate_disulfide_pair_candidate(input.atoms, gap_runs, a, b)
                && matches!(
                    geom.evidence,
                    DisulfideEvidenceKind::SgHeavyAtomVerified
                        | DisulfideEvidenceKind::CbConvergentQuantizedSgFallback
                )
            {
                let (atom_i, atom_j) = if a.atom_idx <= b.atom_idx {
                    (a.atom_idx, b.atom_idx)
                } else {
                    (b.atom_idx, a.atom_idx)
                };
                candidates.push(DisulfideCandidateEdge {
                    atom_i,
                    atom_j,
                    cost_milli_a: disulfide_candidate_cost_milli_a(geom),
                    geom,
                });
            }
        }
    }
    for edge in solve_optimal_disulfide_matching(&candidates) {
        if !mask[edge.atom_i] && !mask[edge.atom_j] {
            mask[edge.atom_i] = true;
            mask[edge.atom_j] = true;
        }
    }
    mask
}

/// Cohesive `&HseSapInput<'_>` Stage-2 anchor-span extractor (`INV-A2-1`, `INV-WAVE4-CORE-ANCHOR-UNION-1`):
/// runs the exact unified Step 1 -> Step 2a -> Step 3a -> Step 2b -> Step 3b pipeline shared with
/// `audit_3d_cysteines`.
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans_with_input(
    input: &HseSapInput<'_>,
) -> (Vec<ModelAtomSpan1>, Vec<ModelAtomSpan1>) {
    let Some(seq) = input.residues else {
        return (Vec::new(), Vec::new());
    };
    let len = input.atoms.len().min(seq.len());
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, len);
    let canon_input = HseSapInput {
        polymer_gap_runs: canon_gaps.as_ref(),
        coord_mode: HseCoordinateMode::DenseModelAtom1Based,
        ..*input
    };
    let chi_frame = valid_chi_frame_for_input(&canon_input);
    let cys_entries = collect_indexed_cysteines(&canon_input, seq, len, chi_frame);
    if cys_entries.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut per_residue_state = vec![None; len];
    let out = run_disulfide_and_metal_pipeline(
        &canon_input,
        None,
        seq,
        chi_frame,
        &cys_entries,
        &mut per_residue_state,
        usize::MAX,
    );
    let disulfide_spans = out
        .disulfide_pairs
        .into_iter()
        .filter_map(|p| ModelAtomSpan1::try_new(p.res_i_1based, p.res_j_1based))
        .collect();
    (out.clique_spans_1based, disulfide_spans)
}

/// Fast $O(|C + H|)$ Stage-2 helper extracting 1-based `(holo_metal_spans, disulfide_bridge_spans)`
/// on `atoms` without running full $O(N^2)$ hemisphere neighbor counts (`INV-WAVE4-CORE-ANCHOR-UNION-1`,
/// `INV-WAVE4-SPINE-DAG-6`).
#[inline]
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
) -> (Vec<ModelAtomSpan1>, Vec<ModelAtomSpan1>) {
    detect_3d_metal_and_disulfide_anchor_spans_with_gaps(
        atoms,
        seq,
        motif_metal_ligand_mask,
        None,
        &[],
    )
}

/// Construct-crop-aware variant of [`detect_3d_metal_and_disulfide_anchor_spans`] that skips
/// excised/unmapped template atoms where `excised_atom_mask[i] == true`.
#[inline]
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans_masked(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
    excised_atom_mask: Option<&[bool]>,
) -> (Vec<ModelAtomSpan1>, Vec<ModelAtomSpan1>) {
    detect_3d_metal_and_disulfide_anchor_spans_with_gaps(
        atoms,
        seq,
        motif_metal_ligand_mask,
        excised_atom_mask,
        &[],
    )
}

/// Polymer-gap-aware variant of [`detect_3d_metal_and_disulfide_anchor_spans_masked`].
///
/// Passes `motif_binuclear_ligand_mask = motif_metal_ligand_mask` so legacy callers without a
/// separate binuclear mask preserve ligands `5..=8` of binuclear clusters (`INV-A2-1`).
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans_with_gaps(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
    excised_atom_mask: Option<&[bool]>,
    gap_runs: &[PolymerGapRun],
) -> (Vec<ModelAtomSpan1>, Vec<ModelAtomSpan1>) {
    detect_3d_metal_and_disulfide_anchor_spans_with_input(&HseSapInput {
        residues: Some(seq),
        excised_atom_mask,
        motif_metal_ligand_mask,
        motif_binuclear_ligand_mask: motif_metal_ligand_mask,
        polymer_gap_runs: gap_runs,
        ..HseSapInput::new(atoms)
    })
}

pub(super) fn audit_3d_cysteines(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
) -> CysAuditOutcome {
    let n = frames.len();
    let mut per_residue_state = vec![None; n];
    let Some(seq) = input.residues else {
        return CysAuditOutcome::empty_with_states(per_residue_state);
    };
    let len = n.min(seq.len());
    let chi_frame = valid_chi_frame_for_input(input);
    let cys_entries = collect_indexed_cysteines(input, seq, len, chi_frame);

    let out = run_disulfide_and_metal_pipeline(
        input,
        Some(frames),
        seq,
        chi_frame,
        &cys_entries,
        &mut per_residue_state,
        MAX_REPORTED_CYS_AUDIT_ENTRIES,
    );
    let metal_coordinated_residues = out
        .metal_coordinated_atoms
        .into_iter()
        .filter_map(|idx| input.atom_pos1_opt(idx))
        .collect();

    if cys_entries.is_empty() {
        return CysAuditOutcome {
            metal_coordinated_cysteines_count: out.metal_cys_count,
            metal_coordinated_residues,
            ..CysAuditOutcome::empty_with_states(per_residue_state)
        };
    }

    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, input.atoms.len());

    // Step 4: Classify remaining unassigned cysteines into ExposedFreeThiol vs. BuriedFreeThiol,
    // abstaining on register-untrusted Cys and their candidate disulfide partners (`INV-CORE-TEMPLATE-MUT-COMP-3`).
    let mut exposed_free_cysteines = Vec::new();
    let (mut exposed_free_cysteines_total_count, mut buried_free_cysteines_count) = (0u16, 0u16);
    let mut ca_blocks: Option<Vec<CaBlockAabb>> = None;
    for entry in &cys_entries {
        let i = entry.atom_idx;
        if per_residue_state[i].is_some()
            || is_mask_set(input.disulfide_register_untrusted_mask, i)
            || super::cys_metal_solver::has_adjacent_untrusted_disulfide_partner(
                input.atoms,
                canon_gaps.as_ref(),
                *entry,
                &cys_entries,
                input.disulfide_register_untrusted_mask,
            )
        {
            continue;
        }
        let up = frames[i].up;
        let is_exposed = !is_mask_set(input.quaternary_interface_mask, i)
            && !is_mask_set(input.membrane_tm_atom_mask, i)
            && up <= SURFACE_LIABILITY_HSE_UP_MAX
            && if let (Some(sg), Some(frame)) = (entry.sg, chi_frame) {
                if ca_blocks.is_none() && len >= CA_BLOCK_MIN_CHAIN_LEN {
                    ca_blocks = Some(CaBlockAabb::from_points_with(&input.atoms[..len], |a| a.ca));
                }
                compute_cys_sg_sasa_a2(input, seq, frame, i, sg, ca_blocks.as_deref())
                    >= CYS_EXPOSED_SG_SASA_MIN_A2
            } else {
                count_backbone_cb_contacts_55a(input.atoms, seq, i)
                    <= CYS_EXPOSED_BACKBONE_CB_CONTACTS_55A_MAX
            };
        if is_exposed {
            per_residue_state[i] = Some(CysRedoxState::ExposedFreeThiol);
            exposed_free_cysteines_total_count =
                exposed_free_cysteines_total_count.saturating_add(1);
            if exposed_free_cysteines.len() < MAX_REPORTED_CYS_AUDIT_ENTRIES
                && let Some(residue_1based) = input.atom_pos1_opt(i)
            {
                exposed_free_cysteines.push(ExposedFreeCysDto {
                    residue_1based,
                    hse_up: up,
                    coord_8a: frames[i].c8,
                });
            }
        } else {
            per_residue_state[i] = Some(CysRedoxState::BuriedFreeThiol);
            buried_free_cysteines_count = buried_free_cysteines_count.saturating_add(1);
        }
    }

    CysAuditOutcome {
        per_residue_state,
        disulfide_pairs: out.disulfide_pairs,
        disulfide_pairs_total_count: out.disulfide_pairs_total_count,
        interchain_disulfide_cysteines_count: out.interchain_disulfide_cysteines_count,
        exposed_free_cysteines,
        exposed_free_cysteines_total_count,
        buried_free_cysteines_count,
        metal_coordinated_cysteines_count: out.metal_cys_count,
        metal_coordinated_residues,
    }
}

pub use super::apo_metal::{
    APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ, APO_METAL_MONONUCLEAR3_MAX_CB_SQ,
    APO_METAL_TETRAD_MAX_CB_VARIANCE, APO_METAL_TETRAD_MAX_PAIRWISE_CB_SQ, ApoMetalSpanCandidates,
    ApoMetalSpanSelection, any_atom_is_covalent_sg_disulfide, max_pairwise_cb_dist_sq,
    min_cross_knuckle_cb_dist_sq, select_apo_metal_span_3d_atoms,
    valid_apo_metal_tetrad_cb_variance,
};

#[cfg(test)]
#[path = "cys_metal_tests.rs"]
mod tests;
