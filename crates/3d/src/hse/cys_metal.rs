//! 3D Cysteine Disulfide Pairing (`INV-CYS-DISULFIDE-EXPOSED-3D-1`, `INV-3D-DISULFIDE-VECTOR-GEOM-1`,
//! `INV-A2-1`, `INV-A2-2`) and `{Cys, His}` Donor-Shell Trilateration / Disjoint Metal Coordination
//! Clique Detection (`INV-WAVE3-METAL-COORD-3D-1`, `INV-WAVE4-CORE-ANCHOR-UNION-1`, `INV-A2-3`, `INV-A2-4`).

use super::cys_metal_solver::{
    LigandDonorAtoms, MetalLigandNode, passes_metal_backbone_prefilter, solve_clique_metal_center,
};
use super::dto::{
    CysRedoxState, DISULFIDE_CA_CUTOFF_A, DISULFIDE_CB_CUTOFF_A, DISULFIDE_CB_NERF_MAX_A,
    DISULFIDE_CB_SHORT_SEP_MAX_A, DISULFIDE_SG_CA_MAX_A, DISULFIDE_SG_CB_MAX_A, DISULFIDE_SG_MAX_A,
    DISULFIDE_SG_MIN_A, DisulfideCysPairDto, ExposedFreeCysDto, HseCoordinateMode, HseSapInput,
    MAX_REPORTED_CYS_AUDIT_ENTRIES, SURFACE_LIABILITY_HSE_UP_MAX,
};
use super::exposure::{ResidueHseFrame, compute_outward_sidechain_unit_vector};
use super::holo_metal::apply_motif_metal_ligand_mask;
use super::{is_mask_set, saturating_1based_u16};
use crate::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, dist_sq, dot, sub,
};
use crate::sidechain::{
    HisDonorAtoms, frame_has_authentic_sidechain_chis, try_reconstruct_cys_sg_from_frame,
    try_reconstruct_his_nd1_ne2_from_frame,
};
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{
    ModelAtom, ModelAtomPos1, PolymerGapRun, Residue, canonicalize_polymer_gap_runs,
    has_gap_run_at_slice, polymer_sep_slice,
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

#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum DisulfidePairingPass {
    /// Pair only cysteines carrying authentic reconstructed `SG` heavy-atom coordinates (`INV-A2-1`, `INV-A2-2`).
    SgVerifiedOnly,
    /// Pair any remaining unassigned cysteines (including `Cβ`-fallback when `chi_slab` is absent).
    AllRemaining,
}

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
        && dist_sq(atoms[lo].c, atoms[hi].n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX
    {
        7
    } else {
        sep
    }
}

/// Evaluates whether two cysteines form a covalent intra-chain disulfide bridge, returning
/// `Some((rank_dist_a, cb_dist_a, ca_dist_a))`. Uses exact reconstructed $S_\gamma\text{–}S_\gamma$
/// geometry (`[1.40, 2.55] Å`, Petersen et al. 1999) whenever both cysteines carry authentic `SG`
/// coordinates, falling back cleanly to orientation-gated $C_\beta$ geometry otherwise.
#[inline]
pub(super) fn evaluate_disulfide_pair_candidate(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    a: IndexedCys,
    b: IndexedCys,
) -> Option<(f32, f32, f32)> {
    if a.atom_idx == b.atom_idx {
        return None;
    }
    let (i, j) = if a.atom_idx <= b.atom_idx {
        (a.atom_idx, b.atom_idx)
    } else {
        (b.atom_idx, a.atom_idx)
    };
    let sep = effective_cys_metal_sep(atoms, gap_runs, i, j);
    if sep < 2 {
        return None;
    }
    let cb_i = resolve_residue_cb(&atoms[i]);
    let cb_j = resolve_residue_cb(&atoms[j]);
    let d_ca = sub(atoms[j].ca, atoms[i].ca);
    let ca_sq = dot(d_ca, d_ca);
    let d_cb = sub(cb_j, cb_i);
    let cb_sq = dot(d_cb, d_cb);
    if !ca_sq.is_finite() || !cb_sq.is_finite() {
        return None;
    }

    if let (Some(sg_a), Some(sg_b)) = (a.sg, b.sg) {
        if ca_sq > DISULFIDE_SG_CA_MAX_A * DISULFIDE_SG_CA_MAX_A
            || cb_sq > DISULFIDE_SG_CB_MAX_A * DISULFIDE_SG_CB_MAX_A
        {
            return None;
        }
        let sg_sq = dist_sq(sg_a, sg_b);
        if !sg_sq.is_finite()
            || !(DISULFIDE_SG_MIN_A * DISULFIDE_SG_MIN_A..=DISULFIDE_SG_MAX_A * DISULFIDE_SG_MAX_A)
                .contains(&sg_sq)
        {
            return None;
        }
        return Some((sg_sq.sqrt(), cb_sq.sqrt(), ca_sq.sqrt()));
    }

    if ca_sq > DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A {
        return None;
    }
    if cb_sq > DISULFIDE_CB_NERF_MAX_A * DISULFIDE_CB_NERF_MAX_A {
        return None;
    }
    if sep <= 3 && cb_sq > DISULFIDE_CB_SHORT_SEP_MAX_A * DISULFIDE_CB_SHORT_SEP_MAX_A {
        return None;
    }
    let cb_dist = cb_sq.sqrt();
    let ca_dist = ca_sq.sqrt();
    let cb_vec_i = sub(cb_i, atoms[i].ca);
    let cb_vec_j = sub(cb_j, atoms[j].ca);
    let proj_i = dot(d_ca, cb_vec_i);
    let proj_j = dot(d_ca, cb_vec_j);
    let convergent = proj_i > 0.0 && proj_j < 0.0;
    let non_divergent = cb_dist <= ca_dist + 0.01 || (cb_dist < ca_dist + 0.30 && convergent);
    if !non_divergent {
        return None;
    }
    if sep <= 3 {
        return (cb_dist <= DISULFIDE_CB_SHORT_SEP_MAX_A).then_some((cb_dist, cb_dist, ca_dist));
    }
    if cb_dist <= 4.05 {
        return Some((cb_dist, cb_dist, ca_dist));
    }
    (cb_dist <= DISULFIDE_CB_CUTOFF_A && convergent).then_some((cb_dist, cb_dist, ca_dist))
}

struct DisulfidePairAccum<'a> {
    per_residue_state: &'a mut [Option<CysRedoxState>],
    disulfide_pairs: &'a mut Vec<DisulfideCysPairDto<ModelAtom>>,
    disulfide_pairs_total_count: &'a mut u16,
    max_reported: usize,
    coord_mode: HseCoordinateMode,
}

fn pair_disulfide_cysteines_pass(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    cys_entries: &[IndexedCys],
    pass: DisulfidePairingPass,
    accum: &mut DisulfidePairAccum<'_>,
) {
    let mut candidates: Vec<(f32, f32, f32, usize, usize)> = Vec::new();
    for (idx_a, &a) in cys_entries.iter().enumerate() {
        if accum.per_residue_state[a.atom_idx].is_some()
            || (pass == DisulfidePairingPass::SgVerifiedOnly && a.sg.is_none())
        {
            continue;
        }
        for &b in cys_entries.iter().skip(idx_a + 1) {
            if accum.per_residue_state[b.atom_idx].is_some()
                || (pass == DisulfidePairingPass::SgVerifiedOnly && b.sg.is_none())
            {
                continue;
            }
            if let Some((rank_dist, cb_dist, ca_dist)) =
                evaluate_disulfide_pair_candidate(atoms, gap_runs, a, b)
            {
                candidates.push((rank_dist, cb_dist, ca_dist, a.atom_idx, b.atom_idx));
            }
        }
    }

    candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });

    for (_, cb_dist, ca_dist, i, j) in candidates {
        if accum.per_residue_state[i].is_none() && accum.per_residue_state[j].is_none() {
            accum.per_residue_state[i] = Some(CysRedoxState::DisulfideBridged);
            accum.per_residue_state[j] = Some(CysRedoxState::DisulfideBridged);
            *accum.disulfide_pairs_total_count =
                accum.disulfide_pairs_total_count.saturating_add(1);
            if accum.disulfide_pairs.len() < accum.max_reported {
                accum.disulfide_pairs.push(DisulfideCysPairDto {
                    res_i_1based: accum.coord_mode.atom_to_pos1(gap_runs, i),
                    res_j_1based: accum.coord_mode.atom_to_pos1(gap_runs, j),
                    cb_distance_a: (cb_dist * 100.0).round() / 100.0,
                    ca_distance_a: (ca_dist * 100.0).round() / 100.0,
                });
            }
        }
    }
}

struct MetalCliqueCommitState<'a> {
    nodes: &'a [MetalLigandNode],
    assigned: &'a mut [bool],
    per_residue_state: &'a mut [Option<CysRedoxState>],
    coordinated_atom_indices: &'a mut Vec<usize>,
    clique_spans_1based: &'a mut Vec<[u16; 2]>,
    metal_cys_count: &'a mut u16,
}

fn commit_disjoint_metal_cliques<const K: usize>(
    mut candidates: Vec<(f32, [usize; K])>,
    state: &mut MetalCliqueCommitState<'_>,
) {
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, group) in candidates {
        if group.iter().all(|&u| {
            !state.assigned[u]
                && (!state.nodes[u].is_cys
                    || state.per_residue_state[state.nodes[u].seq_idx].is_none())
        }) {
            let mut min_pos = u16::MAX;
            let mut max_pos = 0u16;
            for u in group {
                state.assigned[u] = true;
                let idx = state.nodes[u].seq_idx;
                let pos_1based = saturating_1based_u16(idx);
                min_pos = min_pos.min(pos_1based);
                max_pos = max_pos.max(pos_1based);
                state.coordinated_atom_indices.push(idx);
                if state.nodes[u].is_cys {
                    state.per_residue_state[idx] = Some(CysRedoxState::MetalCoordinated);
                    *state.metal_cys_count = state.metal_cys_count.saturating_add(1);
                }
            }
            if min_pos <= max_pos {
                state.clique_spans_1based.push([min_pos, max_pos]);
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
            if is_mask_set(ctx.input.topology_exclude_mask, i) {
                return false;
            }
            // Exclude every Step-1 reserved ligand (both Cys and His) and every DisulfideBridged Cys.
            if ctx.step1_reserved_atoms.binary_search(&i).is_ok() {
                return false;
            }
            if is_cys && per_residue_state[i].is_some() {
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

struct LigandAdjacencyCsr {
    offsets: Vec<usize>,
    data: Vec<usize>,
    edge_mat: Vec<bool>,
}

fn build_ligand_adjacency_csr(nodes: &[MetalLigandNode]) -> LigandAdjacencyCsr {
    let m = nodes.len();
    let mut offsets = Vec::with_capacity(m + 1);
    offsets.push(0);
    let mut data = Vec::new();
    let mut edge_mat = vec![false; m * m];
    for u in 0..m {
        for v in (u + 1)..m {
            if passes_metal_backbone_prefilter(&nodes[u], &nodes[v]) {
                data.push(v);
                edge_mat[u * m + v] = true;
                edge_mat[v * m + u] = true;
            }
        }
        offsets.push(data.len());
    }
    LigandAdjacencyCsr {
        offsets,
        data,
        edge_mat,
    }
}

fn detect_metal_cliques_4(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    csr: &LigandAdjacencyCsr,
    state: &mut MetalCliqueCommitState<'_>,
) {
    let nodes = state.nodes;
    let m = nodes.len();
    let mut cliques4: Vec<(f32, [usize; 4])> = Vec::new();
    for u0 in 0..m {
        let nbrs = &csr.data[csr.offsets[u0]..csr.offsets[u0 + 1]];
        for (p1, &u1) in nbrs.iter().enumerate() {
            for (p2, &u2) in nbrs.iter().enumerate().skip(p1 + 1) {
                if !csr.edge_mat[u1 * m + u2] {
                    continue;
                }
                for &u3 in nbrs.iter().skip(p2 + 1) {
                    if csr.edge_mat[u1 * m + u3]
                        && csr.edge_mat[u2 * m + u3]
                        && let Some(err) = solve_clique_metal_center(
                            atoms,
                            gap_runs,
                            &[&nodes[u0], &nodes[u1], &nodes[u2], &nodes[u3]],
                        )
                    {
                        cliques4.push((err, [u0, u1, u2, u3]));
                    }
                }
            }
        }
    }
    commit_disjoint_metal_cliques(cliques4, state);
}

fn detect_metal_cliques_3(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    csr: &LigandAdjacencyCsr,
    state: &mut MetalCliqueCommitState<'_>,
) {
    let nodes = state.nodes;
    let m = nodes.len();
    let is_avail = |u: usize, st: &MetalCliqueCommitState<'_>| {
        !st.assigned[u] && (!nodes[u].is_cys || st.per_residue_state[nodes[u].seq_idx].is_none())
    };
    let mut cliques3: Vec<(f32, [usize; 3])> = Vec::new();
    for u0 in 0..m {
        if !is_avail(u0, state) {
            continue;
        }
        let nbrs = &csr.data[csr.offsets[u0]..csr.offsets[u0 + 1]];
        for (p1, &u1) in nbrs.iter().enumerate() {
            if !is_avail(u1, state) {
                continue;
            }
            for &u2 in nbrs.iter().skip(p1 + 1) {
                if is_avail(u2, state)
                    && csr.edge_mat[u1 * m + u2]
                    && let Some(err) = solve_clique_metal_center(
                        atoms,
                        gap_runs,
                        &[&nodes[u0], &nodes[u1], &nodes[u2]],
                    )
                {
                    cliques3.push((err, [u0, u1, u2]));
                }
            }
        }
    }
    commit_disjoint_metal_cliques(cliques3, state);
}

fn collect_indexed_cysteines(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    len: usize,
    chi_frame: Option<&AnchoredTorsionFrame>,
) -> Vec<IndexedCys> {
    (0..len)
        .filter(|&i| seq[i] == Residue::C && !is_mask_set(input.topology_exclude_mask, i))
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
    clique_spans_1based: Vec<[u16; 2]>,
}

/// Unified Step 1a (verified inter-chain disulfides) -> Step 1b (holo/motif metal ligands) ->
/// Step 2a (`SG`-verified disulfides) -> Step 3a (4-ligand metal cliques) -> Step 2b ($C_\beta$-fallback
/// disulfides) -> Step 3b (3-ligand metal cliques) pipeline shared by both [`audit_3d_cysteines`] and
/// [`detect_3d_metal_and_disulfide_anchor_spans_with_input`] (`INV-A2-1`..`INV-A2-4`,
/// `INV-D3-INTERCHAIN-DISULFIDE-1`, `INV-S1B-3`).
fn run_disulfide_and_metal_pipeline(
    input: &HseSapInput<'_>,
    frames: Option<&[ResidueHseFrame]>,
    seq: &[Residue],
    chi_frame: Option<&AnchoredTorsionFrame>,
    cys_entries: &[IndexedCys],
    per_residue_state: &mut [Option<CysRedoxState>],
    max_reported_disulfides: usize,
) -> PipelineOutcome {
    // Step 1a: Reserve verified inter-chain covalent SG-SG disulfides FIRST (`INV-S1B-3`)
    // so proximity-based holo-metal masks (e.g. hexameric Zn-insulin near Cys B7) never hijack a
    // verified inter-chain disulfide partner into `MetalCoordinated`.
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

    // Step 1b: Reserve remaining verified holo/motif metal ligands (`INV-A2-1`), populating both
    // unassigned Cys and His while skipping any Cys already claimed in Step 1a.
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
                },
            );
        };

    // Step 2a: Pair all SG-verified covalent disulfides FIRST before ANY geometry-only metal clique.
    run_disulfide_pass(DisulfidePairingPass::SgVerifiedOnly, per_residue_state);

    let ctx = MetalCliqueDetectCtx {
        input,
        frames,
        seq,
        chi_frame,
        step1_reserved_atoms: &metal_coordinated_atoms,
    };
    let nodes = collect_metal_ligand_nodes(&ctx, per_residue_state);
    let mut clique_spans_1based = Vec::new();
    let mut clique_atoms = Vec::new();
    let mut clique_cys_count = 0u16;

    if nodes.len() >= 3 {
        let csr = build_ligand_adjacency_csr(&nodes);
        let mut assigned = vec![false; nodes.len()];
        // Step 3a: 4-ligand metal cliques (`|K| = 4`, rejecting any intra-clique non-local disulfide).
        let mut commit_4 = MetalCliqueCommitState {
            nodes: &nodes,
            assigned: &mut assigned,
            per_residue_state,
            coordinated_atom_indices: &mut clique_atoms,
            clique_spans_1based: &mut clique_spans_1based,
            metal_cys_count: &mut clique_cys_count,
        };
        detect_metal_cliques_4(input.atoms, input.polymer_gap_runs, &csr, &mut commit_4);
        // Step 2b: Pair any remaining Cβ-fallback disulfides before 3-ligand metal cliques.
        run_disulfide_pass(DisulfidePairingPass::AllRemaining, per_residue_state);
        // Step 3b: 3-ligand metal cliques (`|K| = 3`) over remaining unassigned `{Cys, His}`.
        let mut commit_3 = MetalCliqueCommitState {
            nodes: &nodes,
            assigned: &mut assigned,
            per_residue_state,
            coordinated_atom_indices: &mut clique_atoms,
            clique_spans_1based: &mut clique_spans_1based,
            metal_cys_count: &mut clique_cys_count,
        };
        detect_metal_cliques_3(input.atoms, input.polymer_gap_runs, &csr, &mut commit_3);
    } else {
        run_disulfide_pass(DisulfidePairingPass::AllRemaining, per_residue_state);
    }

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
                && !is_mask_set(input.topology_exclude_mask, i)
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
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for (idx_a, &a) in sg_cys.iter().enumerate() {
        for &b in sg_cys.iter().skip(idx_a + 1) {
            if let Some((sg_dist, _, _)) =
                evaluate_disulfide_pair_candidate(input.atoms, gap_runs, a, b)
            {
                candidates.push((sg_dist, a.atom_idx, b.atom_idx));
            }
        }
    }
    candidates.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    for (_, i, j) in candidates {
        if !mask[i] && !mask[j] {
            mask[i] = true;
            mask[j] = true;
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
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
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
        .map(|p| [p.res_i_1based.get(), p.res_j_1based.get()])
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
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
    detect_3d_metal_and_disulfide_anchor_spans_with_gaps(
        atoms,
        seq,
        motif_metal_ligand_mask,
        None,
        &[],
    )
}

/// Construct-crop-aware variant of [`detect_3d_metal_and_disulfide_anchor_spans`] that skips
/// excised/unmapped template atoms where `topology_exclude_mask[i] == true`.
#[inline]
#[must_use]
pub fn detect_3d_metal_and_disulfide_anchor_spans_masked(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    motif_metal_ligand_mask: Option<&[bool]>,
    topology_exclude_mask: Option<&[bool]>,
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
    detect_3d_metal_and_disulfide_anchor_spans_with_gaps(
        atoms,
        seq,
        motif_metal_ligand_mask,
        topology_exclude_mask,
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
    topology_exclude_mask: Option<&[bool]>,
    gap_runs: &[PolymerGapRun],
) -> (Vec<[u16; 2]>, Vec<[u16; 2]>) {
    detect_3d_metal_and_disulfide_anchor_spans_with_input(&HseSapInput {
        residues: Some(seq),
        topology_exclude_mask,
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
        .map(|idx| input.atom_pos1(idx))
        .collect();

    if cys_entries.is_empty() {
        return CysAuditOutcome {
            metal_coordinated_cysteines_count: out.metal_cys_count,
            metal_coordinated_residues,
            ..CysAuditOutcome::empty_with_states(per_residue_state)
        };
    }

    // Step 4: Classify remaining unassigned cysteines into ExposedFreeThiol vs. BuriedFreeThiol.
    let mut exposed_free_cysteines = Vec::new();
    let (mut exposed_free_cysteines_total_count, mut buried_free_cysteines_count) = (0u16, 0u16);
    for entry in &cys_entries {
        let i = entry.atom_idx;
        if per_residue_state[i].is_some() {
            continue;
        }
        let up = frames[i].up;
        if !is_mask_set(input.quaternary_interface_mask, i) && up <= SURFACE_LIABILITY_HSE_UP_MAX {
            per_residue_state[i] = Some(CysRedoxState::ExposedFreeThiol);
            exposed_free_cysteines_total_count =
                exposed_free_cysteines_total_count.saturating_add(1);
            if exposed_free_cysteines.len() < MAX_REPORTED_CYS_AUDIT_ENTRIES {
                exposed_free_cysteines.push(ExposedFreeCysDto {
                    residue_1based: input.atom_pos1(i),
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

#[cfg(test)]
#[path = "cys_metal_tests.rs"]
mod tests;
