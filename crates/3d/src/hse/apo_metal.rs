//! Apo Structural Metal-Binding Motif 3D $C_\beta$ Coordination-Shell Geometric Screening
//! (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
//!
//! Corroborates or refutes 1D multi-knuckle `{Cys, His}` structural metal motifs
//! (`Mononuclear4Symmetric`, `Mononuclear4Asymmetric3Plus1` `NifQ`, `Binuclear8` `PHD` hexad, and
//! default-knuckle fallback) directly in apo 3D $C_\beta$ coordinates (without `HETATM` metal ion
//! coordinates) using empirically bounded tetrahedral/cluster $C_\beta$ distance envelopes with
//! fail-closed bounds checking and per-atom/per-pair finiteness validation.

use crate::math::{dist_sq_finite, is_finite_xyz};
use crate::nerf::BackboneResidueAtoms;
use crate::state3di::resolve_residue_cb;
use pvault_core::prosite::{MetalClusterStoichiometry, StructuralMetalMotifSpan};
use pvault_core::types::Residue;

/// Maximum cross-knuckle $d(C_\beta, C_\beta)^2$ (`11.50^2 = 132.25 Å²`) bridging N- and C-knuckle
/// ligands of an apo structural metal-binding motif (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
pub const APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ: f32 = 11.50 * 11.50;
/// Maximum pairwise $d(C_\beta, C_\beta)^2$ (`11.50^2 = 132.25 Å²`) across a 4-ligand mononuclear
/// apo metal coordination site (Harding 2004 mononuclear diameter, matching `cys_metal_solver`).
pub const APO_METAL_MONONUCLEAR4_MAX_PAIRWISE_CB_SQ: f32 = 11.50 * 11.50;
/// Maximum pairwise $d(C_\beta, C_\beta)^2$ (`18.0^2 = 324.0 Å²`) across a binuclear 2-Zn
/// cross-braced apo metal cluster (PHD / RING hexad/octad).
pub const APO_METAL_BINUCLEAR_MAX_PAIRWISE_CB_SQ: f32 = 18.0 * 18.0;
/// Maximum normalized 6-edge $C_\beta$ variance (`sum((d_k - mean)^2) / mean^2 <= 0.75`) for a
/// tetrahedral apo metal coordination shell (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
pub const APO_METAL_TETRAD_MAX_CB_VARIANCE: f32 = 0.75;
/// Maximum pairwise $d(C_\beta, C_\beta)^2$ (`13.50^2 = 182.25 Å²`) for a 3-ligand mononuclear
/// metal center.
pub const APO_METAL_MONONUCLEAR3_MAX_CB_SQ: f32 = 13.50 * 13.50;

/// 3D geometric corroboration outcome for a 1D structural metal-binding motif span
/// (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApoMetalSpanSelection {
    Corroborated(Vec<usize>),
    Refuted,
    UnmodeledFallback(Vec<usize>),
}

/// Cohesive borrowed input for [`select_apo_metal_span_3d_atoms`].
#[derive(Copy, Clone)]
pub struct ApoMetalSpanCandidates<'a> {
    pub construct_residues: &'a [Residue],
    pub span: &'a StructuralMetalMotifSpan,
    pub n_candidates: &'a [(u16, usize)],
    pub c_candidates: &'a [(u16, usize)],
    pub default_n_atoms: &'a [usize],
    pub default_c_atoms: &'a [usize],
    pub atoms: &'a [BackboneResidueAtoms],
}

#[inline]
fn resolve_finite_cb(atoms: &[BackboneResidueAtoms], idx: usize) -> Option<[f32; 3]> {
    let cb = resolve_residue_cb(atoms.get(idx)?);
    is_finite_xyz(cb).then_some(cb)
}

/// Evaluates normalized 6-edge $C_\beta$ variance for a candidate mononuclear 4-ligand apo metal
/// coordination tetrad, returning `None` (failing closed) if any index is out of bounds, any
/// $C_\beta$ is non-finite, any edge exceeds [`APO_METAL_MONONUCLEAR4_MAX_PAIRWISE_CB_SQ`], or
/// the shell is collapsed/distorted.
#[must_use]
pub fn valid_apo_metal_tetrad_cb_variance(
    atoms: &[BackboneResidueAtoms],
    tet: [usize; 4],
) -> Option<f32> {
    let cbs = [
        resolve_finite_cb(atoms, tet[0])?,
        resolve_finite_cb(atoms, tet[1])?,
        resolve_finite_cb(atoms, tet[2])?,
        resolve_finite_cb(atoms, tet[3])?,
    ];
    let mut edges = [0.0f32; 6];
    let mut k = 0usize;
    for u in 0..4 {
        for v in (u + 1)..4 {
            let sq = dist_sq_finite(cbs[v], cbs[u])?;
            if sq > APO_METAL_MONONUCLEAR4_MAX_PAIRWISE_CB_SQ {
                return None;
            }
            edges[k] = sq.sqrt();
            k += 1;
        }
    }
    let mean = edges.iter().sum::<f32>() / 6.0;
    if !mean.is_finite() || mean <= 1.0e-4 {
        return None;
    }
    let sq_dev: f32 = edges.iter().map(|&d| (d - mean) * (d - mean)).sum();
    let var = sq_dev / (mean * mean);
    (var.is_finite() && var <= APO_METAL_TETRAD_MAX_CB_VARIANCE).then_some(var)
}

/// Computes the minimum cross-knuckle squared $C_\beta$ distance between `mapped_n` and `mapped_c`,
/// failing closed (`None`) if either slice is empty, any index is out of bounds, or any evaluated
/// atom/pair is non-finite.
#[must_use]
pub fn min_cross_knuckle_cb_dist_sq(
    atoms: &[BackboneResidueAtoms],
    mapped_n: &[usize],
    mapped_c: &[usize],
) -> Option<f32> {
    if mapped_n.is_empty() || mapped_c.is_empty() {
        return None;
    }
    let mut min_sq = f32::INFINITY;
    for &a in mapped_n {
        let cb_a = resolve_finite_cb(atoms, a)?;
        for &b in mapped_c {
            let cb_b = resolve_finite_cb(atoms, b)?;
            let sq = dist_sq_finite(cb_b, cb_a)?;
            if sq < min_sq {
                min_sq = sq;
            }
        }
    }
    min_sq.is_finite().then_some(min_sq)
}

/// Computes the maximum pairwise squared $C_\beta$ distance across `mapped`, failing closed
/// (`None`) if any index is out of bounds or any evaluated atom/pair is non-finite.
#[must_use]
pub fn max_pairwise_cb_dist_sq(atoms: &[BackboneResidueAtoms], mapped: &[usize]) -> Option<f32> {
    let mut max_sq = 0.0f32;
    for (i, &a) in mapped.iter().enumerate() {
        let cb_a = resolve_finite_cb(atoms, a)?;
        for &b in &mapped[(i + 1)..] {
            let cb_b = resolve_finite_cb(atoms, b)?;
            let sq = dist_sq_finite(cb_b, cb_a)?;
            if sq > max_sq {
                max_sq = sq;
            }
        }
    }
    Some(max_sq)
}

fn select_symmetric_tetrad_atoms(
    cand_n: &[(u16, usize)],
    cand_c: &[(u16, usize)],
    atoms: &[BackboneResidueAtoms],
) -> ApoMetalSpanSelection {
    let mut best: Option<(f32, usize, [usize; 4])> = None;
    for i1 in 0..cand_n.len() {
        for i2 in (i1 + 1)..cand_n.len() {
            let (p_n1, a_n1) = cand_n[i1];
            let (p_n2, a_n2) = cand_n[i2];
            if p_n2 < p_n1.saturating_add(2) {
                continue;
            }
            for j1 in 0..cand_c.len() {
                let (p_c1, a_c1) = cand_c[j1];
                if p_c1 < p_n2.saturating_add(2) {
                    continue;
                }
                for &(p_c2, a_c2) in &cand_c[(j1 + 1)..] {
                    if p_c2 < p_c1.saturating_add(2) {
                        continue;
                    }
                    if !min_cross_knuckle_cb_dist_sq(atoms, &[a_n1, a_n2], &[a_c1, a_c2])
                        .is_some_and(|sq| sq <= APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ)
                    {
                        continue;
                    }
                    let Some(var) =
                        valid_apo_metal_tetrad_cb_variance(atoms, [a_n1, a_n2, a_c1, a_c2])
                    else {
                        continue;
                    };
                    let cx2c = usize::from(p_n2 - p_n1 == 3) + usize::from(p_c2 - p_c1 == 3);
                    let take = best.is_none_or(|(b_var, b_cx2c, _)| {
                        if (var - b_var).abs() <= 1.0e-5 {
                            cx2c > b_cx2c
                        } else {
                            var < b_var
                        }
                    });
                    if take {
                        best = Some((var, cx2c, [a_n1, a_n2, a_c1, a_c2]));
                    }
                }
            }
        }
    }
    best.map_or(ApoMetalSpanSelection::Refuted, |(_, _, tet)| {
        ApoMetalSpanSelection::Corroborated(tet.to_vec())
    })
}

fn select_nifq_tetrad_atoms(
    construct_residues: &[Residue],
    cand_n: &[(u16, usize)],
    cand_c: &[(u16, usize)],
    atoms: &[BackboneResidueAtoms],
) -> Option<ApoMetalSpanSelection> {
    let mut any_grammar = false;
    let mut best: Option<(f32, [usize; 4])> = None;
    for i1 in 0..cand_n.len() {
        for i2 in (i1 + 1)..cand_n.len() {
            for i3 in (i2 + 1)..cand_n.len() {
                let (n1, n2, n3) = (cand_n[i1], cand_n[i2], cand_n[i3]);
                if n2.0 < n1.0.saturating_add(2) || n3.0 < n2.0.saturating_add(2) {
                    continue;
                }
                for &c1 in cand_c {
                    if c1.0 < n3.0.saturating_add(2)
                        || !StructuralMetalMotifSpan::is_valid_nifq_tetrad(
                            construct_residues,
                            [n1.0, n2.0, n3.0, c1.0],
                        )
                    {
                        continue;
                    }
                    any_grammar = true;
                    if !min_cross_knuckle_cb_dist_sq(atoms, &[n1.1, n2.1, n3.1], &[c1.1])
                        .is_some_and(|sq| sq <= APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ)
                    {
                        continue;
                    }
                    let Some(var) =
                        valid_apo_metal_tetrad_cb_variance(atoms, [n1.1, n2.1, n3.1, c1.1])
                    else {
                        continue;
                    };
                    if best.is_none_or(|(b_var, _)| var < b_var) {
                        best = Some((var, [n1.1, n2.1, n3.1, c1.1]));
                    }
                }
            }
        }
    }
    if let Some((_, tet)) = best {
        Some(ApoMetalSpanSelection::Corroborated(tet.to_vec()))
    } else if any_grammar {
        Some(ApoMetalSpanSelection::Refuted)
    } else {
        None
    }
}

fn select_phd_hexad_atoms(
    construct_residues: &[Residue],
    cand_n: &[(u16, usize)],
    cand_c: &[(u16, usize)],
    atoms: &[BackboneResidueAtoms],
) -> Option<ApoMetalSpanSelection> {
    let mut any_grammar = false;
    let mut best: Option<(f32, [usize; 6])> = None;
    for i1 in 0..cand_n.len() {
        for i2 in (i1 + 1)..cand_n.len() {
            let (n1, n2) = (cand_n[i1], cand_n[i2]);
            for j1 in 0..cand_c.len() {
                for j2 in (j1 + 1)..cand_c.len() {
                    for j3 in (j2 + 1)..cand_c.len() {
                        for &c6 in &cand_c[(j3 + 1)..] {
                            let (c3, c4, h5) = (cand_c[j1], cand_c[j2], cand_c[j3]);
                            if !StructuralMetalMotifSpan::is_valid_phd_hexad(
                                construct_residues,
                                [n1.0, n2.0, c3.0, c4.0, h5.0, c6.0],
                            ) {
                                continue;
                            }
                            any_grammar = true;
                            if !min_cross_knuckle_cb_dist_sq(
                                atoms,
                                &[n1.1, n2.1],
                                &[c3.1, c4.1, h5.1, c6.1],
                            )
                            .is_some_and(|sq| sq <= APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ)
                            {
                                continue;
                            }
                            let Some(var) =
                                valid_apo_metal_tetrad_cb_variance(atoms, [n1.1, n2.1, h5.1, c6.1])
                            else {
                                continue;
                            };
                            let hex = [n1.1, n2.1, c3.1, c4.1, h5.1, c6.1];
                            if !max_pairwise_cb_dist_sq(atoms, &hex)
                                .is_some_and(|sq| sq <= APO_METAL_BINUCLEAR_MAX_PAIRWISE_CB_SQ)
                            {
                                continue;
                            }
                            if best.is_none_or(|(b_var, _)| var < b_var) {
                                best = Some((var, hex));
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some((_, hex)) = best {
        Some(ApoMetalSpanSelection::Corroborated(hex.to_vec()))
    } else if any_grammar {
        Some(ApoMetalSpanSelection::Refuted)
    } else {
        None
    }
}

/// Evaluates 3D $C_\beta$ coordination-shell geometry for a 1D structural metal-binding motif span
/// (`Mononuclear4Symmetric`, `Mononuclear4Asymmetric3Plus1` `NifQ`, `Binuclear8` `PHD` hexad, and
/// default-knuckle fallback), failing closed to [`ApoMetalSpanSelection::Refuted`] on out-of-bounds
/// atom indices or non-finite coordinates (`INV-WAVE4-APO-METAL-CYS-MASK-2`).
#[must_use]
pub fn select_apo_metal_span_3d_atoms(cand: &ApoMetalSpanCandidates<'_>) -> ApoMetalSpanSelection {
    match cand.span.stoichiometry {
        MetalClusterStoichiometry::Mononuclear4Symmetric
            if cand.n_candidates.len() >= 2 && cand.c_candidates.len() >= 2 =>
        {
            return select_symmetric_tetrad_atoms(cand.n_candidates, cand.c_candidates, cand.atoms);
        }
        MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1
            if cand.n_candidates.len() >= 3 && !cand.c_candidates.is_empty() =>
        {
            if let Some(sel) = select_nifq_tetrad_atoms(
                cand.construct_residues,
                cand.n_candidates,
                cand.c_candidates,
                cand.atoms,
            ) {
                return sel;
            }
        }
        MetalClusterStoichiometry::Binuclear8
            if cand.span.motif_id == "phd_zinc_finger"
                && cand.n_candidates.len() >= 2
                && cand.c_candidates.len() >= 4 =>
        {
            if let Some(sel) = select_phd_hexad_atoms(
                cand.construct_residues,
                cand.n_candidates,
                cand.c_candidates,
                cand.atoms,
            ) {
                return sel;
            }
        }
        _ => {}
    }

    if !cand.default_n_atoms.is_empty() && !cand.default_c_atoms.is_empty() {
        let Some(min_cb_sq) =
            min_cross_knuckle_cb_dist_sq(cand.atoms, cand.default_n_atoms, cand.default_c_atoms)
        else {
            return ApoMetalSpanSelection::Refuted;
        };
        let mut combined =
            Vec::with_capacity(cand.default_n_atoms.len() + cand.default_c_atoms.len());
        combined.extend_from_slice(cand.default_n_atoms);
        combined.extend_from_slice(cand.default_c_atoms);
        let max_reach_sq = match cand.span.stoichiometry {
            MetalClusterStoichiometry::Mononuclear3 => APO_METAL_MONONUCLEAR3_MAX_CB_SQ,
            MetalClusterStoichiometry::Mononuclear4Symmetric
            | MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1 => {
                APO_METAL_MONONUCLEAR4_MAX_PAIRWISE_CB_SQ
            }
            MetalClusterStoichiometry::Binuclear8 => APO_METAL_BINUCLEAR_MAX_PAIRWISE_CB_SQ,
        };
        if min_cb_sq <= APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ
            && max_pairwise_cb_dist_sq(cand.atoms, &combined)
                .is_some_and(|max_sq| max_sq <= max_reach_sq)
        {
            ApoMetalSpanSelection::Corroborated(combined)
        } else {
            ApoMetalSpanSelection::Refuted
        }
    } else {
        let mut combined =
            Vec::with_capacity(cand.default_n_atoms.len() + cand.default_c_atoms.len());
        combined.extend(
            cand.default_n_atoms
                .iter()
                .copied()
                .filter(|&a| a < cand.atoms.len()),
        );
        combined.extend(
            cand.default_c_atoms
                .iter()
                .copied()
                .filter(|&a| a < cand.atoms.len()),
        );
        ApoMetalSpanSelection::UnmodeledFallback(combined)
    }
}

/// Returns `true` iff any atom index in `atoms` is already marked as a covalent $S_\gamma$–$S_\gamma$
/// disulfide cysteine in `sg_disulfide_cys_mask`.
#[inline]
#[must_use]
pub fn any_atom_is_covalent_sg_disulfide(atoms: &[usize], sg_disulfide_cys_mask: &[bool]) -> bool {
    atoms
        .iter()
        .any(|&a| sg_disulfide_cys_mask.get(a).copied().unwrap_or(false))
}
