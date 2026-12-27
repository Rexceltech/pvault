//! Broken Native 3D Disulfide Partner Detection (`pvault_3d::hse::excised_disulfide`).
//!
//! Identifies modeled unpaired construct cysteines whose covalent native 3D disulfide partner in
//! an intact experimental template was either excised by construct truncation/deletion
//! (`ExcisedByTruncation`) or substituted to a non-cysteine residue (`MutatedToNonCys`), reusing
//! the exact canonical Petersen et al. (1999) geometry check (`evaluate_disulfide_pair_candidate`)
//! and 1-to-1 graph matching (`solve_optimal_disulfide_matching`, `INV-W8-1`).

use super::cys_matching_and_sasa::{
    DisulfideCandidateEdge, disulfide_candidate_cost_milli_a, evaluate_disulfide_pair_candidate,
    solve_optimal_disulfide_matching,
};
use super::cys_metal::{DisulfideEvidenceKind, IndexedCys};
use crate::math::is_finite_xyz;
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use crate::sidechain::{frame_has_authentic_sidechain_chis, try_reconstruct_cys_sg_from_frame};
use pvault_core::types::{PolymerGapRun, RawDisulfidePair, Residue};

/// Closed 1-byte cause classifying why a native 3D disulfide partner is missing from the construct
/// (`INV-W8-1`; `size_of::<BrokenDisulfideCause>() == 1`, `size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BrokenDisulfideCause {
    /// Native partner template atom is absent/unmapped in the full construct (truncation/deletion).
    ExcisedByTruncation = 1,
    /// Native partner template atom is mapped in the construct to a non-cysteine substitution.
    MutatedToNonCys = 2,
}

const _: () = assert!(core::mem::size_of::<BrokenDisulfideCause>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BrokenDisulfideCause>>() == 1);

/// Typed record of a modeled unpaired construct cysteine whose covalent native 3D disulfide
/// partner in the intact template was broken (`INV-W8-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BrokenNativeDisulfidePartner {
    /// 0-based template atom index of the retained unpaired construct cysteine.
    pub retained_cys_atom_idx: usize,
    /// 0-based template atom index of the broken native disulfide partner cysteine.
    pub partner_atom_idx: usize,
    /// Closed cause (`ExcisedByTruncation` vs. `MutatedToNonCys`).
    pub cause: BrokenDisulfideCause,
    /// Substituted construct residue when `cause == BrokenDisulfideCause::MutatedToNonCys`
    /// (guaranteed `Some(r)` with `r != Residue::C`); `None` for `ExcisedByTruncation`.
    pub mutant_residue: Option<Residue>,
}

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
    /// Optional per-template-atom mapped construct residue slice (`len >= atoms.len()`), populated
    /// strictly when the template alignment is high-identity (`>= 80%`) or explicitly
    /// parent-anchored so natural ortholog substitutions on unanchored queries never false-fire
    /// (`INV-W8-1`).
    pub construct_residue_at_atom: Option<&'a [Option<Residue>]>,
    /// Optional authoritative `PV3DSSB1` native intra-chain disulfide pairs (`res_i < res_j`),
    /// ensuring stretched cryo-EM disulfides (`4.75–4.96 Å`) still trigger `EXCISED_DISULFIDE_PARTNER`
    /// when one partner is mutated or truncated (`INV-P3D-MMCIF-SSBOND-1`).
    pub authoritative_disulfide_pairs: &'a [RawDisulfidePair],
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

#[inline]
fn classify_broken_partner_atom(
    input: &ExcisedDisulfidePartnerInput<'_>,
    partner_idx: usize,
) -> Option<(BrokenDisulfideCause, Option<Residue>)> {
    if input.unmapped_atom_mask[partner_idx] {
        return Some((BrokenDisulfideCause::ExcisedByTruncation, None));
    }
    let mutant = input
        .construct_residue_at_atom
        .and_then(|map| map.get(partner_idx).copied().flatten())
        .filter(|&r| r != Residue::C)?;
    Some((BrokenDisulfideCause::MutatedToNonCys, Some(mutant)))
}

/// Solves canonical 1-to-1 intramolecular disulfide pairs `(atom_i, atom_j)` (`atom_i < atom_j`)
/// across an intact native template using Petersen et al. (1999) geometry
/// ([`evaluate_disulfide_pair_candidate`]) and optimal bipartite matching
/// ([`solve_optimal_disulfide_matching`]).
#[must_use]
pub fn solve_native_template_disulfide_pairs(
    atoms: &[BackboneResidueAtoms],
    native_residues: &[Residue],
    gap_runs: &[PolymerGapRun],
    chi_frame: Option<&AnchoredTorsionFrame>,
) -> Vec<(usize, usize)> {
    solve_native_template_disulfide_pairs_with_authoritative(
        atoms,
        native_residues,
        gap_runs,
        chi_frame,
        &[],
    )
}

/// Variant of [`solve_native_template_disulfide_pairs`] that seeds authoritative `PV3DSSB1`
/// intra-chain disulfide pairs ahead of Petersen et al. (1999) geometric matching so stretched
/// cryo-EM disulfides (`4.75–4.96 Å`) are preserved (`INV-P3D-MMCIF-SSBOND-1`).
#[must_use]
pub fn solve_native_template_disulfide_pairs_with_authoritative(
    atoms: &[BackboneResidueAtoms],
    native_residues: &[Residue],
    gap_runs: &[PolymerGapRun],
    chi_frame: Option<&AnchoredTorsionFrame>,
    authoritative_pairs: &[RawDisulfidePair],
) -> Vec<(usize, usize)> {
    let n = atoms.len();
    if n < 2 || native_residues.len() < n {
        return Vec::new();
    }
    let mut paired: Vec<Option<usize>> = vec![None; n];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for &p in authoritative_pairs {
        let i = usize::from(p.res_i);
        let j = usize::from(p.res_j);
        if i < j
            && j < n
            && native_residues[i] == Residue::C
            && native_residues[j] == Residue::C
            && is_finite_xyz(atoms[i].ca)
            && is_finite_xyz(atoms[j].ca)
            && paired[i].is_none()
            && paired[j].is_none()
        {
            paired[i] = Some(j);
            paired[j] = Some(i);
            pairs.push((i, j));
        }
    }
    let valid_chi = chi_frame.filter(|f| frame_has_authentic_sidechain_chis(f, n));
    let mut cys_entries = Vec::new();
    for idx in 0..n {
        if paired[idx].is_none()
            && native_residues[idx] == Residue::C
            && is_finite_xyz(atoms[idx].ca)
        {
            let sg =
                valid_chi.and_then(|f| try_reconstruct_cys_sg_from_frame(&atoms[idx], f, n, idx));
            cys_entries.push(IndexedCys { atom_idx: idx, sg });
        }
    }
    if cys_entries.len() >= 2 {
        for sg_only in [true, false] {
            if sg_only && valid_chi.is_none() {
                continue;
            }
            let candidates = collect_native_disulfide_candidates(
                atoms,
                gap_runs,
                &cys_entries,
                &paired,
                sg_only,
            );
            for edge in solve_optimal_disulfide_matching(&candidates) {
                if paired[edge.atom_i].is_none() && paired[edge.atom_j].is_none() {
                    paired[edge.atom_i] = Some(edge.atom_j);
                    paired[edge.atom_j] = Some(edge.atom_i);
                    pairs.push((edge.atom_i, edge.atom_j));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Identifies modeled unpaired construct cysteines whose covalent native 3D disulfide partner in
/// the intact template was either excised (`unmapped_atom_mask[partner] == true`) or substituted
/// to a non-cysteine residue (`construct_residue_at_atom[partner] == Some(r != C)`).
///
/// Runs the exact canonical Petersen et al. (1999) geometry check
/// ([`evaluate_disulfide_pair_candidate`]) and 1-to-1 graph matching
/// ([`solve_optimal_disulfide_matching`]) on the intact native template cysteine graph so a native
/// template cysteine already covalently paired to a closer third native cysteine can never falsely
/// match a construct cysteine.
///
/// Returns sorted, deduplicated [`BrokenNativeDisulfidePartner`] entries (`INV-W8-1`).
#[must_use]
pub fn find_excised_native_disulfide_partners(
    input: &ExcisedDisulfidePartnerInput<'_>,
) -> Vec<BrokenNativeDisulfidePartner> {
    let n = input.atoms.len();
    if n < 2
        || input.mapped_unpaired_cys_atoms.is_empty()
        || input.native_residues.len() < n
        || input.unmapped_atom_mask.len() < n
    {
        return Vec::new();
    }
    let has_broken_native_cys = (0..n).any(|idx| {
        input.native_residues[idx] == Residue::C
            && is_finite_xyz(input.atoms[idx].ca)
            && classify_broken_partner_atom(input, idx).is_some()
    });
    if !has_broken_native_cys {
        return Vec::new();
    }
    let pairs = solve_native_template_disulfide_pairs_with_authoritative(
        input.atoms,
        input.native_residues,
        input.gap_runs,
        input.chi_frame,
        input.authoritative_disulfide_pairs,
    );
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut paired: Vec<Option<usize>> = vec![None; n];
    for (i, j) in pairs {
        paired[i] = Some(j);
        paired[j] = Some(i);
    }

    let mut out = Vec::new();
    for &a in input.mapped_unpaired_cys_atoms {
        if a < n
            && input.native_residues[a] == Residue::C
            && let Some(b) = paired[a]
            && let Some((cause, mutant_residue)) = classify_broken_partner_atom(input, b)
        {
            out.push(BrokenNativeDisulfidePartner {
                retained_cys_atom_idx: a,
                partner_atom_idx: b,
                cause,
                mutant_residue,
            });
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}
