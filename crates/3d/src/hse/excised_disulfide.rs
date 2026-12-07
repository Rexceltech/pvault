//! Excised Native 3D Disulfide Partner Detection (`pvault_3d::hse::excised_disulfide`).
//!
//! Identifies modeled unpaired construct cysteines whose covalent native 3D disulfide partner in
//! an intact experimental template was excised by construct truncation/deletion, reusing the exact
//! canonical Petersen et al. (1999) geometry check (`evaluate_disulfide_pair_candidate`) and
//! 1-to-1 graph matching (`solve_optimal_disulfide_matching`).

use super::cys_matching_and_sasa::{
    DisulfideCandidateEdge, disulfide_candidate_cost_milli_a, evaluate_disulfide_pair_candidate,
    solve_optimal_disulfide_matching,
};
use super::cys_metal::{DisulfideEvidenceKind, IndexedCys};
use crate::math::is_finite_xyz;
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use crate::sidechain::{frame_has_authentic_sidechain_chis, try_reconstruct_cys_sg_from_frame};
use pvault_core::types::{PolymerGapRun, Residue};

/// Input parameters for [`find_excised_native_disulfide_partners`].
pub struct ExcisedDisulfidePartnerInput<'a> {
    /// Intact native template backbone atoms (`0..atoms.len()`).
    pub atoms: &'a [BackboneResidueAtoms],
    /// Intact native template residue sequence aligned 1:1 with `atoms`.
    pub native_residues: &'a [Residue],
    /// Canonical polymer gap runs for `atoms`.
    pub gap_runs: &'a [PolymerGapRun],
    /// Optional authentic sidechain torsion frame for exact `SG` heavy-atom reconstruction.
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
    /// 0-based template atom indices of modeled construct cysteines currently unpaired
    /// (excluding excised, disulfide-paired, inter-chain SS, metal-coordinated, and
    /// register-untrusted atoms).
    pub mapped_unpaired_cys_atoms: &'a [usize],
    /// Per-template-atom boolean mask (`len >= atoms.len()`) where `true` indicates the native
    /// template atom is absent/unmapped from the full construct (excised by truncation/deletion).
    pub unmapped_atom_mask: &'a [bool],
}

fn collect_native_disulfide_candidates(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    cys_entries: &[IndexedCys],
    paired: &[Option<usize>],
    sg_only: bool,
) -> Vec<DisulfideCandidateEdge> {
    let mut candidates = Vec::new();
    for (idx_a, &a) in cys_entries.iter().enumerate() {
        if paired[a.atom_idx].is_some() || (sg_only && a.sg.is_none()) {
            continue;
        }
        for &b in cys_entries.iter().skip(idx_a + 1) {
            if paired[b.atom_idx].is_some() || (sg_only && b.sg.is_none()) {
                continue;
            }
            if let Some(geom) = evaluate_disulfide_pair_candidate(atoms, gap_runs, a, b) {
                if sg_only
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
    candidates
}

/// Identifies modeled unpaired construct cysteines whose covalent native 3D disulfide partner in
/// the intact template was excised from the construct (`unmapped_atom_mask[partner] == true`).
///
/// Runs the exact canonical Petersen et al. (1999) geometry check
/// ([`evaluate_disulfide_pair_candidate`]) and 1-to-1 graph matching
/// ([`solve_optimal_disulfide_matching`]) on the intact native template cysteine graph so a native
/// template cysteine already covalently paired to a closer third native cysteine can never falsely
/// match a construct cysteine.
///
/// Returns sorted, deduplicated `(mapped_unpaired_atom_idx, excised_partner_atom_idx)` pairs.
#[must_use]
pub fn find_excised_native_disulfide_partners(
    input: &ExcisedDisulfidePartnerInput<'_>,
) -> Vec<(usize, usize)> {
    let n = input.atoms.len();
    if n < 2
        || input.mapped_unpaired_cys_atoms.is_empty()
        || input.native_residues.len() < n
        || input.unmapped_atom_mask.len() < n
    {
        return Vec::new();
    }
    let has_unmapped_native_cys = (0..n).any(|idx| {
        input.native_residues[idx] == Residue::C
            && input.unmapped_atom_mask[idx]
            && is_finite_xyz(input.atoms[idx].ca)
    });
    if !has_unmapped_native_cys {
        return Vec::new();
    }
    let valid_chi = input
        .chi_frame
        .filter(|f| frame_has_authentic_sidechain_chis(f, n));
    let mut cys_entries = Vec::new();
    for idx in 0..n {
        if input.native_residues[idx] == Residue::C && is_finite_xyz(input.atoms[idx].ca) {
            let sg = valid_chi
                .and_then(|f| try_reconstruct_cys_sg_from_frame(&input.atoms[idx], f, n, idx));
            cys_entries.push(IndexedCys { atom_idx: idx, sg });
        }
    }
    if cys_entries.len() < 2 {
        return Vec::new();
    }

    let mut paired: Vec<Option<usize>> = vec![None; n];
    for sg_only in [true, false] {
        if sg_only && valid_chi.is_none() {
            continue;
        }
        let candidates = collect_native_disulfide_candidates(
            input.atoms,
            input.gap_runs,
            &cys_entries,
            &paired,
            sg_only,
        );
        for edge in solve_optimal_disulfide_matching(&candidates) {
            if paired[edge.atom_i].is_none() && paired[edge.atom_j].is_none() {
                paired[edge.atom_i] = Some(edge.atom_j);
                paired[edge.atom_j] = Some(edge.atom_i);
            }
        }
    }

    let mut out = Vec::new();
    for &a in input.mapped_unpaired_cys_atoms {
        if a < n
            && input.native_residues[a] == Residue::C
            && let Some(b) = paired[a]
            && input.unmapped_atom_mask[b]
        {
            out.push((a, b));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}
