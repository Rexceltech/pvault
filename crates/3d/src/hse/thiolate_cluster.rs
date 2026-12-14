//! Step 3c: 3D-corroborated polynuclear metallothionein thiolate-cage classification
//! (Blindauer & Leszczyszyn 2010, *Nat. Prod. Rep.* 27:720–741; `INV-S3B-COFACTOR-STEREOCHEM-2`).
//!
//! Runs strictly AFTER Steps 1a–3b when `ApoMetalTrilaterationMode::Enabled` and classifies
//! cysteines inside hyper-dense polynuclear `C-x(0,2)-C` thiolate cages (`>= 6` Cys across `>= 4`
//! `C-x(0,2)-C` knuckles within `<= 45 aa` at `>= 25%` local Cys density, corroborated as a
//! compact 3D cluster via `<= 10.50 Å` $C_\beta$ single-linkage) as `MetalCoordinated`, strictly
//! enforcing:
//! - zero disulfide overlap (both `SG`-verified and $C_\beta$-fallback, within `8.00 Å` $C_\beta$),
//! - MSA metal-ligand conservation gating when `Neff >= 20`, and
//! - respect for Step 1b mononuclear `K = 4` saturation caps.

use super::cys_metal::IndexedCys;
use super::dto::{ApoMetalTrilaterationMode, CysRedoxState, HseSapInput};
use super::{is_mask_set, saturating_1based_u16};
use crate::nerf::{BackboneResidueAtoms, dist_sq};
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{ModelAtomSpan1, Residue};

/// Maximum pairwise $C_\beta\text{–}C_\beta$ distance (`10.50 Å`) linking adjacent thiolates inside
/// a compact 3D polynuclear metallothionein `M3S9`/`M4S11` cluster (rejects extended non-metal
/// Cys-rich filaments/coils such as KRTAPs).
const METALLOTHIONEIN_3D_CLUSTER_CB_MAX_SQ: f32 = 10.50 * 10.50;
/// Minimum $C_\beta\text{–}C_\beta$ separation (`8.00 Å`) required from any `DisulfideBridged`
/// cysteine before Step 3c may classify unassigned cysteines as `MetalCoordinated`.
const DISULFIDE_EXCLUSION_CB_MAX_SQ: f32 = 8.00 * 8.00;

pub(super) struct ThiolateClusterCommit<'a> {
    pub(super) per_residue_state: &'a mut [Option<CysRedoxState>],
    pub(super) metal_coordinated_atoms: &'a mut Vec<usize>,
    pub(super) clique_spans_1based: &'a mut Vec<ModelAtomSpan1>,
    pub(super) metal_cys_count: &'a mut u16,
}

#[inline]
fn window_has_disulfide_or_near_disulfide(
    atoms: &[BackboneResidueAtoms],
    per_residue_state: &[Option<CysRedoxState>],
    disulfide_atoms: &[usize],
    window_atoms: &[usize],
) -> bool {
    for &idx in window_atoms {
        if per_residue_state.get(idx).copied().flatten() == Some(CysRedoxState::DisulfideBridged) {
            return true;
        }
        let cb = resolve_residue_cb(&atoms[idx]);
        if disulfide_atoms.iter().any(|&d_idx| {
            dist_sq(cb, resolve_residue_cb(&atoms[d_idx])) <= DISULFIDE_EXCLUSION_CB_MAX_SQ
        }) {
            return true;
        }
    }
    false
}

fn commit_thiolate_cluster_atoms(
    seq: &[Residue],
    atoms_to_promote: &[usize],
    commit: &mut ThiolateClusterCommit<'_>,
) {
    let mut min_idx = usize::MAX;
    let mut max_idx = 0usize;
    let mut promoted_any = false;
    for &idx in atoms_to_promote {
        if seq.get(idx).copied() == Some(Residue::C)
            && commit
                .per_residue_state
                .get(idx)
                .copied()
                .flatten()
                .is_none()
        {
            commit.per_residue_state[idx] = Some(CysRedoxState::MetalCoordinated);
            *commit.metal_cys_count = commit.metal_cys_count.saturating_add(1);
            commit.metal_coordinated_atoms.push(idx);
            min_idx = min_idx.min(idx);
            max_idx = max_idx.max(idx);
            promoted_any = true;
        }
    }
    if promoted_any
        && let Some(span) = ModelAtomSpan1::from_raw_1based(
            saturating_1based_u16(min_idx),
            saturating_1based_u16(max_idx),
        )
    {
        commit.clique_spans_1based.push(span);
    }
}

/// Promotes every connected 3D single-linkage component (`<= 10.50 Å` $C_\beta$) of size `>= 6`
/// inside `cage_cys` that has zero disulfide proximity.
fn promote_compact_3d_cage_components(
    atoms: &[BackboneResidueAtoms],
    seq: &[Residue],
    disulfide_atoms: &[usize],
    cage_cys: &[usize],
    commit: &mut ThiolateClusterCommit<'_>,
) {
    let mut visited = vec![false; cage_cys.len()];
    let mut queue = Vec::with_capacity(cage_cys.len());
    let mut comp = Vec::with_capacity(cage_cys.len());
    for start in 0..cage_cys.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        comp.clear();
        queue.push(start);
        while let Some(u) = queue.pop() {
            let u_atom = cage_cys[u];
            comp.push(u_atom);
            let cb_u = resolve_residue_cb(&atoms[u_atom]);
            for v in 0..cage_cys.len() {
                if !visited[v]
                    && dist_sq(cb_u, resolve_residue_cb(&atoms[cage_cys[v]]))
                        <= METALLOTHIONEIN_3D_CLUSTER_CB_MAX_SQ
                {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        if comp.len() >= 6
            && !window_has_disulfide_or_near_disulfide(
                atoms,
                commit.per_residue_state,
                disulfide_atoms,
                &comp,
            )
        {
            commit_thiolate_cluster_atoms(seq, &comp, commit);
        }
    }
}

/// Step 3c: 3D-corroborated polynuclear metallothionein thiolate-cage classifier (`>= 6` Cys
/// across `>= 4` `C-x(0,2)-C` knuckles within `<= 45 aa` at `>= 25%` local Cys density, forming a
/// compact `<= 10.50 Å` $C_\beta$ 3D cluster; Blindauer & Leszczyszyn 2010).
pub(super) fn run_dense_metallothionein_thiolate_cage_step(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    cys_entries: &[IndexedCys],
    commit: &mut ThiolateClusterCommit<'_>,
) {
    if input.apo_metal_trilateration_mode != ApoMetalTrilaterationMode::Enabled {
        return;
    }
    let len = input.atoms.len().min(seq.len());
    let cages = pvault_core::prosite::detect_dense_cys_thiolate_cages(&seq[..len]);
    if cages.is_empty() {
        return;
    }
    let disulfide_atoms: Vec<usize> = cys_entries
        .iter()
        .filter_map(|e| {
            (commit.per_residue_state[e.atom_idx] == Some(CysRedoxState::DisulfideBridged))
                .then_some(e.atom_idx)
        })
        .collect();
    let msa_gate = input.msa_metal_ligand_conservation;
    let mut cage_cys: Vec<usize> = Vec::new();
    for cage in cages {
        let win_has_ss = (cage.start_0based..cage.end_0based_excl).any(|i| {
            commit.per_residue_state.get(i).copied().flatten()
                == Some(CysRedoxState::DisulfideBridged)
        });
        if win_has_ss {
            continue;
        }
        cage_cys.clear();
        for (idx, &res) in seq
            .iter()
            .enumerate()
            .take(cage.end_0based_excl)
            .skip(cage.start_0based)
        {
            let state = commit.per_residue_state.get(idx).copied().flatten();
            let rejected_by_mononuclear_cap =
                state.is_none() && is_mask_set(input.motif_metal_ligand_mask, idx);
            if res == Residue::C
                && input.includes_atom(idx)
                && !is_mask_set(input.excised_atom_mask, idx)
                && !is_mask_set(input.disulfide_register_untrusted_mask, idx)
                && !rejected_by_mononuclear_cap
                && msa_gate.is_none_or(|cons| cons.accepts_geometry3d_ligand(idx))
            {
                cage_cys.push(idx);
            }
        }
        if cage_cys.len() >= 6 {
            promote_compact_3d_cage_components(
                input.atoms,
                seq,
                &disulfide_atoms,
                &cage_cys,
                commit,
            );
        }
    }
}
