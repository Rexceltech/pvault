//! Authoritative mmCIF `_struct_conn` / PDB `SSBOND` (`PV3DSSB1`) disulfide overlay and covalent
//! `SG`-disulfide mask extraction (`INV-P3D-MMCIF-SSBOND-1`, `INV-A2-1`,
//! `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).

use super::cys_matching_and_sasa::{
    DisulfideCandidateEdge, disulfide_candidate_cost_milli_a, evaluate_disulfide_pair_candidate,
    solve_optimal_disulfide_matching,
};
use super::cys_metal::{
    DisulfideEvidenceKind, IndexedCys, is_predicted_modeled_atom, resolve_cys_sg_at,
    valid_chi_frame_for_input,
};
use super::dto::{CysRedoxState, DisulfideCysPairDto, HseSapInput};
use super::is_mask_set;
use crate::nerf::dist_sq;
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{ModelAtom, Residue, canonicalize_polymer_gap_runs};

#[inline]
fn is_eligible_authoritative_disulfide_cys(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    len: usize,
    idx: usize,
) -> bool {
    idx < len
        && seq[idx] == Residue::C
        && input.includes_atom(idx)
        && !is_mask_set(input.excised_atom_mask, idx)
        && !is_mask_set(input.disulfide_register_untrusted_mask, idx)
}

pub(super) fn apply_authoritative_pv3dssb1_disulfides(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    max_reported_disulfides: usize,
    per_residue_state: &mut [Option<CysRedoxState>],
    disulfide_pairs: &mut Vec<DisulfideCysPairDto<ModelAtom>>,
    disulfide_pairs_total_count: &mut u16,
    interchain_disulfide_cysteines_count: &mut u16,
) {
    let len = per_residue_state
        .len()
        .min(seq.len())
        .min(input.atoms.len());
    // 1. Intra-chain authoritative pairs (precedes inter-chain, matching Stage 4 CYS partition)
    for &pair in input.authoritative_disulfide_pairs {
        let i = usize::from(pair.res_i);
        let j = usize::from(pair.res_j);
        if i >= j
            || !is_eligible_authoritative_disulfide_cys(input, seq, len, i)
            || !is_eligible_authoritative_disulfide_cys(input, seq, len, j)
            || per_residue_state[i].is_some()
            || per_residue_state[j].is_some()
        {
            continue;
        }
        per_residue_state[i] = Some(CysRedoxState::DisulfideBridged);
        per_residue_state[j] = Some(CysRedoxState::DisulfideBridged);
        *disulfide_pairs_total_count = disulfide_pairs_total_count.saturating_add(1);
        if disulfide_pairs.len() < max_reported_disulfides
            && let (Some(res_i_1based), Some(res_j_1based)) = (
                input
                    .coord_mode
                    .atom_to_pos1_opt(input.polymer_gap_runs, input.atoms.len(), i),
                input
                    .coord_mode
                    .atom_to_pos1_opt(input.polymer_gap_runs, input.atoms.len(), j),
            )
        {
            let cb_a = dist_sq(
                resolve_residue_cb(&input.atoms[i]),
                resolve_residue_cb(&input.atoms[j]),
            )
            .sqrt();
            let ca_a = dist_sq(input.atoms[i].ca, input.atoms[j].ca).sqrt();
            disulfide_pairs.push(DisulfideCysPairDto {
                res_i_1based,
                res_j_1based,
                cb_distance_a: (cb_a * 100.0).round() / 100.0,
                ca_distance_a: (ca_a * 100.0).round() / 100.0,
            });
        }
    }
    // 2. Inter-chain authoritative disulfide positions (including symmetry-mate homodimers)
    for &pos in input.authoritative_interchain_disulfide_positions {
        let i = usize::from(pos);
        if is_eligible_authoritative_disulfide_cys(input, seq, len, i)
            && per_residue_state[i].is_none()
        {
            per_residue_state[i] = Some(CysRedoxState::DisulfideBridged);
            *interchain_disulfide_cysteines_count =
                interchain_disulfide_cysteines_count.saturating_add(1);
        }
    }
}

pub(super) fn apply_interchain_disulfide_mask(
    ic_mask: Option<&[bool]>,
    cys_entries: &[IndexedCys],
    per_residue_state: &mut [Option<CysRedoxState>],
) -> u16 {
    let Some(ic_mask) = ic_mask else {
        return 0;
    };
    let mut count = 0u16;
    for entry in cys_entries {
        let idx = entry.atom_idx;
        if per_residue_state[idx].is_none() && ic_mask.get(idx).copied().unwrap_or(false) {
            per_residue_state[idx] = Some(CysRedoxState::DisulfideBridged);
            count = count.saturating_add(1);
        }
    }
    count
}

/// Computes a chain-wide 0-based boolean mask of cysteines participating in verified covalent
/// disulfides: authoritative `PV3DSSB1` intra-chain & inter-chain disulfides (applied before any
/// `chi_frame` check so `> 3.50 Å` cryo-EM and stretched `4.75–4.96 Å` pairs refute speculative
/// 1D apo metal motifs) PLUS geometric $S_\gamma\text{–}S_\gamma$ disulfide bonds
/// ($d(S_\gamma, S_\gamma) \in [1.70, 2.55]\text{ \AA}$ direct or convergent fallback in
/// $[1.50, 1.70) \cup (2.55, 2.95]\text{ \AA}$, respecting `native_residues` and strictly
/// excluding verified `holo_exclude_mask` metal ligands, `INV-A2-1`, `INV-P3D-MMCIF-SSBOND-1`).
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
    // Tier 2 (Verified PDB Holo Metal > Authoritative PV3DSSB1 Disulfide > 1D Apo Metal Motifs):
    // mark authoritative PV3DSSB1 intra-chain pairs and inter-chain positions BEFORE any
    // `chi_frame == None` early return so `> 3.50 Å` cryo-EM templates still guard against
    // speculative 1D apo metal motif capture (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).
    for &pair in input.authoritative_disulfide_pairs {
        let i = usize::from(pair.res_i);
        let j = usize::from(pair.res_j);
        if i < j
            && is_eligible_authoritative_disulfide_cys(input, seq, len, i)
            && is_eligible_authoritative_disulfide_cys(input, seq, len, j)
            && !is_mask_set(holo_exclude_mask, i)
            && !is_mask_set(holo_exclude_mask, j)
            && !mask[i]
            && !mask[j]
        {
            mask[i] = true;
            mask[j] = true;
        }
    }
    for &pos in input.authoritative_interchain_disulfide_positions {
        let i = usize::from(pos);
        if is_eligible_authoritative_disulfide_cys(input, seq, len, i)
            && !is_mask_set(holo_exclude_mask, i)
        {
            mask[i] = true;
        }
    }
    let Some(chi_frame) = valid_chi_frame_for_input(input) else {
        return mask;
    };
    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, len);
    let gap_runs = canon_gaps.as_ref();
    let predicted_modeled_mask = input.quality_track.build_predicted_modeled_mask(
        input.atoms,
        input.excised_atom_mask,
        gap_runs,
        input.min_predicted_plddt,
    );
    let sg_cys: Vec<IndexedCys> = (0..len)
        .filter(|&i| {
            !mask[i]
                && seq[i] == Residue::C
                && input.includes_atom(i)
                && !is_mask_set(input.excised_atom_mask, i)
                && is_predicted_modeled_atom(predicted_modeled_mask.as_deref(), i)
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
