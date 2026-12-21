//! Backbone peptide continuity, $\alpha$-helical geometry, Kabsch–Sander DSSP core helpers,
//! and 3D `H-x(3)-H` third-ligand metal-coordination search (`INV-COFACTOR-3D-HELIX-GATE-1`,
//! `INV-LANE1-DSSP-PROLINE-2`).

use super::is_mask_set;
use crate::math::{dist_sq, dot, sub};
use crate::nerf::{BackboneResidueAtoms, has_peptide_bond_continuity};
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{
    PolymerGapRun, Residue, canonicalize_polymer_gap_runs, has_gap_run_at_slice, polymer_sep_slice,
};

const CA_CONTIGUOUS_DIST_SQ_MAX: f32 = 4.5 * 4.5;

#[inline]
pub(super) fn is_peptide_window_contiguous(
    atoms: &[BackboneResidueAtoms],
    start: usize,
    end_inclusive: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if gap_runs.is_empty() {
        (start..end_inclusive).all(|k| {
            dist_sq(atoms[k].ca, atoms[k + 1].ca) <= CA_CONTIGUOUS_DIST_SQ_MAX
                && has_peptide_bond_continuity(&atoms[k], &atoms[k + 1])
        })
    } else {
        (start..end_inclusive).all(|k| {
            !has_gap_run_at_slice(gap_runs, k + 1)
                && dist_sq(atoms[k].ca, atoms[k + 1].ca) <= CA_CONTIGUOUS_DIST_SQ_MAX
                && has_peptide_bond_continuity(&atoms[k], &atoms[k + 1])
        })
    }
}

#[inline]
fn is_alpha_helical_i_i4_segment_canonical(
    atoms: &[BackboneResidueAtoms],
    start_idx: usize,
    canon_gap_runs: &[PolymerGapRun],
) -> bool {
    if start_idx + 4 >= atoms.len() {
        return false;
    }
    let d3 = sub(atoms[start_idx + 3].ca, atoms[start_idx].ca);
    let d3_sq = dot(d3, d3);
    let d4 = sub(atoms[start_idx + 4].ca, atoms[start_idx].ca);
    let d4_sq = dot(d4, d4);
    (20.25..=33.64).contains(&d3_sq)
        && (25.00..=46.24).contains(&d4_sq)
        && is_peptide_window_contiguous(atoms, start_idx, start_idx + 4, canon_gap_runs)
}

/// Returns `true` if the 5-residue segment `start_idx ..= start_idx + 4` has canonical
/// $\alpha$-helical backbone $C_\alpha$ geometry ($d_{C_\alpha}(i, i+3)^2 \in [20.25, 33.64]\text{ \AA}^2$
/// and $d_{C_\alpha}(i, i+4)^2 \in [25.00, 46.24]\text{ \AA}^2$, i.e. $4.5..5.8\text{ \AA}$ and $5.0..6.8\text{ \AA}$)
/// **and** zero internal peptide breaks (`INV-COFACTOR-3D-HELIX-GATE-1`, `INV-POLYMER-SEP-AND-3DI-BREAK-BIJECTION-3`).
#[inline]
#[must_use]
pub fn is_alpha_helical_i_i4_segment(atoms: &[BackboneResidueAtoms], start_idx: usize) -> bool {
    is_alpha_helical_i_i4_segment_canonical(atoms, start_idx, &[])
}

/// Polymer-gap-aware variant of [`is_alpha_helical_i_i4_segment`].
#[inline]
#[must_use]
pub fn is_alpha_helical_i_i4_segment_with_gaps(
    atoms: &[BackboneResidueAtoms],
    start_idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_alpha_helical_i_i4_segment_canonical(atoms, start_idx, canon_gaps.as_ref())
}

/// Returns `true` if 0-based `idx` belongs to any overlapping 5-residue $\alpha$-helical segment.
#[inline]
#[must_use]
pub fn is_residue_in_alpha_helix_3d(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    is_residue_in_alpha_helix_3d_with_gaps(atoms, idx, &[])
}

/// Polymer-gap-aware variant of [`is_residue_in_alpha_helix_3d`].
#[inline]
#[must_use]
pub fn is_residue_in_alpha_helix_3d_with_gaps(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if idx >= atoms.len() {
        return false;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    let canon_slice = canon_gaps.as_ref();
    (idx.saturating_sub(4)..=idx)
        .any(|h| is_alpha_helical_i_i4_segment_canonical(atoms, h, canon_slice))
}

/// Closed residue-sequence context for Kabsch–Sander (1983) DSSP secondary-structure evaluation
/// (`INV-LANE1-DSSP-PROLINE-2`).
#[derive(Copy, Clone, Debug)]
pub enum DsspResidueContext<'a> {
    /// Residue identities are supplied; Proline (`Residue::P`) is physically excluded from
    /// backbone amide `N-H` H-bond donation (Kabsch & Sander 1983).
    WithResidues(&'a [Residue]),
    /// Backbone-only geometry without sequence identities (legacy fallback; cannot exclude Proline).
    BackboneOnly,
}

impl<'a> DsspResidueContext<'a> {
    #[inline]
    #[must_use]
    pub const fn as_option(self) -> Option<&'a [Residue]> {
        match self {
            Self::WithResidues(res) => Some(res),
            Self::BackboneOnly => None,
        }
    }
}

/// Returns `true` if residue `idx` belongs to an $\alpha$-helix or paired $\beta$-sheet secondary-structure
/// core (exact Kabsch & Sander 1983 H-bond DSSP) that must be protected from `SERp` surface-entropy
/// reduction mutagenesis (`3D-15`, Derewenda 2004/2011).
///
/// **Limitation**: Without residue identities, Proline amide `N-H` exclusion cannot be enforced.
/// Callers that hold `residues` should prefer [`is_helical_or_sheet_core_with_residues_and_gaps`]
/// (or call [`crate::dssp::compute_dssp_secondary_structure_with_gaps`] once per chain in $O(N)$ expected time).
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    is_helical_or_sheet_core_canonical(atoms, DsspResidueContext::BackboneOnly, idx, &[])
}

#[inline]
pub(super) fn is_helical_or_sheet_core_canonical(
    atoms: &[BackboneResidueAtoms],
    ctx: DsspResidueContext<'_>,
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if idx >= atoms.len() {
        return false;
    }
    crate::dssp::compute_dssp_secondary_structure_with_gaps(atoms, ctx.as_option(), gap_runs)
        .is_core(idx)
}

/// Polymer-gap-aware variant of [`is_helical_or_sheet_core`] (`INV-POLYMER-SEP-AND-3DI-BREAK-BIJECTION-3`).
///
/// **Limitation**: Without residue identities, Proline amide `N-H` exclusion cannot be enforced;
/// prefer [`is_helical_or_sheet_core_with_residues_and_gaps`] whenever sequence identities are available.
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core_with_gaps(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_helical_or_sheet_core_canonical(
        atoms,
        DsspResidueContext::BackboneOnly,
        idx,
        canon_gaps.as_ref(),
    )
}

/// Residue- and polymer-gap-aware Kabsch–Sander (1983) DSSP core predicate (`INV-LANE1-DSSP-PROLINE-2`),
/// passing `Some(residues)` so Proline residues never fabricate physically impossible amide `N-H`
/// hydrogen-bond donors.
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core_with_residues_and_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_helical_or_sheet_core_canonical(
        atoms,
        DsspResidueContext::WithResidues(residues),
        idx,
        canon_gaps.as_ref(),
    )
}

/// Finds the closest 0-based index of a sequence-distant 3rd divalent metal-coordinating residue
/// (`Cys, His, Asp, Glu`) when `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad
/// (`INV-WAVE3-METAL-COORD-3D-1`, `INV-WAVE5-HX3H-3D-ONLY-1`).
#[inline]
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> Option<usize> {
    find_3d_third_metal_ligand_near_hx3h_masked(atoms, residues, start_idx, None)
}

/// Construct-crop-aware variant of [`find_3d_third_metal_ligand_near_hx3h`].
#[inline]
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h_masked(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
    excised_atom_mask: Option<&[bool]>,
) -> Option<usize> {
    find_3d_third_metal_ligand_near_hx3h_with_gaps(
        atoms,
        residues,
        start_idx,
        excised_atom_mask,
        &[],
    )
}

/// Polymer-gap-aware variant of [`find_3d_third_metal_ligand_near_hx3h_masked`].
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h_with_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
    excised_atom_mask: Option<&[bool]>,
    gap_runs: &[PolymerGapRun],
) -> Option<usize> {
    let n = atoms.len().min(residues.len());
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let gap_runs = canon_gaps.as_ref();
    if start_idx + 4 >= n
        || is_mask_set(excised_atom_mask, start_idx)
        || is_mask_set(excised_atom_mask, start_idx + 4)
        || !is_alpha_helical_i_i4_segment_canonical(&atoms[..n], start_idx, gap_runs)
    {
        return None;
    }
    let cb0 = resolve_residue_cb(&atoms[start_idx]);
    let cb4 = resolve_residue_cb(&atoms[start_idx + 4]);
    let mid = [
        f32::midpoint(cb0[0], cb4[0]),
        f32::midpoint(cb0[1], cb4[1]),
        f32::midpoint(cb0[2], cb4[2]),
    ];
    let mut best: Option<(usize, f32)> = None;
    for (k, &res) in residues.iter().take(n).enumerate() {
        let sep0 = polymer_sep_slice(gap_runs, k.min(start_idx), k.max(start_idx));
        let sep4 = polymer_sep_slice(gap_runs, k.min(start_idx + 4), k.max(start_idx + 4));
        if is_mask_set(excised_atom_mask, k) || sep0 < 6 || sep4 < 6 {
            continue;
        }
        if !matches!(res, Residue::C | Residue::H | Residue::D | Residue::E) {
            continue;
        }
        let cb_k = resolve_residue_cb(&atoms[k]);
        let d0 = sub(cb_k, cb0);
        let d4 = sub(cb_k, cb4);
        if dot(d0, d0).min(dot(d4, d4)) < 3.20 * 3.20 {
            continue;
        }
        let dm = sub(cb_k, mid);
        let dm_sq = dot(dm, dm);
        if dm_sq <= 8.00 * 8.00 && best.is_none_or(|(_, b_sq)| dm_sq < b_sq) {
            best = Some((k, dm_sq));
        }
    }
    best.map(|(k, _)| k)
}

/// Returns `true` if `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad with a 3rd ligand.
#[inline]
#[must_use]
pub fn has_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> bool {
    find_3d_third_metal_ligand_near_hx3h(atoms, residues, start_idx).is_some()
}
