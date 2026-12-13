//! 3D Globular Fold Authority Classifier (`Lobanov et al., 2008` Flory compactness scaling
//! `R_g / N^(1/3)`, non-local tertiary contact density, and principal gyration-tensor planarity
//! rejection; `INV-3D-FIBRIL-PLANARITY-1`, `INV-D2-SERP-APPLICABILITY-5`, `INV-AUDIT-PARITY-3`).

use super::dto::PerResidue3dQuality;
use crate::math::{is_finite_xyz, sym3x3_eigenvalues_desc};
use crate::nerf::BackboneResidueAtoms;

/// Minimum structured residue count (`30 aa`) required to classify a 3D folded globular core.
pub const MIN_FOLDED_CORE_AA: usize = 30;

/// Closed 1-byte classification of whether a 3D template represents a genuine compact globular
/// fold capable of anchoring folded domains and refuting 1D disorder predictions (`Lobanov et al.,
/// 2008` Flory scaling `R_g / N^(1/3)` + non-local tertiary contact density `|i - j| >= 12`,
/// `d_Ca < 8.0 Å`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GlobularFoldAuthority {
    GlobularCompact = 1,
    NonGlobularExtended = 2,
}

const _: () = assert!(core::mem::size_of::<GlobularFoldAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GlobularFoldAuthority>>() == 1);

/// Minimum non-local (`|i - j| >= 12`, `d_Ca < 8.0 Å`) tertiary contact fraction
/// required for an extended (`R_g / N^(1/3) > 3.5 Å`) 3D structure to retain globular authority.
const NON_GLOBULAR_MAX_LR_CONTACT_FRAC: f64 = 0.20;
/// Strict non-local tertiary contact floor below which any `>= 30 aa` structure lacks a globular
/// fold even when curved (e.g., curved amphipathic/micelle-bound helical hairpins lacking tertiary
/// core packing).
const NON_GLOBULAR_STRICT_LR_CONTACT_FLOOR: f64 = 0.05;
/// `Lobanov et al. (2008)` Flory compactness ceiling (`R_g / N^(1/3)`) separating globular
/// proteins (`~2.2–2.8 Å`) from extended single helices and unfolded IDPs.
const NON_GLOBULAR_FLORY_RG_RATIO_MIN: f64 = 3.5;
/// Minimal 3D gyration principal semi-axis (`sigma_3 = sqrt(lambda_3) < 1.45 Å`) and flatness
/// ratio (`sqrt(lambda_3 / lambda_1) < 0.14`) separating single-layer planar cross-beta amyloid
/// fibril protomers (bounded by the `4.75 Å` cross-beta inter-rung repeat -> `sigma_3 ~ 0.5–1.2 Å`)
/// from genuine 3D folds including compact 2-helix antiparallel alpha-hairpins
/// (`INV-3D-FIBRIL-PLANARITY-1`).
const NON_GLOBULAR_MIN_SEMI_AXIS_A: f64 = 1.45;
const NON_GLOBULAR_MIN_FLATNESS_RATIO: f64 = 0.14;
const GYRATION_DEGENERATE_LAMBDA_MAX: f64 = 1e-9;

/// Evaluates [`GlobularFoldAuthority`] over the finite-coordinate subset of `atoms0` selected by
/// `include_atom`, returning `None` when fewer than [`MIN_FOLDED_CORE_AA`] atoms qualify.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "atom counts <= 16,384 fit losslessly in IEEE-754 f64 mantissa (53 bits)"
)]
pub fn evaluate_subset_fold_authority(
    atoms0: &[BackboneResidueAtoms],
    lr_atom_mask: &[bool],
    include_atom: impl Fn(usize) -> bool,
) -> Option<GlobularFoldAuthority> {
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_z = 0.0_f64;
    let mut count = 0usize;
    let mut lr_hits = 0usize;

    for (idx, atom) in atoms0.iter().enumerate() {
        if !is_finite_xyz(atom.ca) || !include_atom(idx) {
            continue;
        }
        sum_x += f64::from(atom.ca[0]);
        sum_y += f64::from(atom.ca[1]);
        sum_z += f64::from(atom.ca[2]);
        count += 1;
        if lr_atom_mask.get(idx).copied().unwrap_or(false) {
            lr_hits += 1;
        }
    }
    if count < MIN_FOLDED_CORE_AA {
        return None;
    }

    let n_f = count as f64;
    let cx = sum_x / n_f;
    let cy = sum_y / n_f;
    let cz = sum_z / n_f;
    let mut g = [[0.0_f64; 3]; 3];
    for (idx, atom) in atoms0.iter().enumerate() {
        if !is_finite_xyz(atom.ca) || !include_atom(idx) {
            continue;
        }
        let dx = f64::from(atom.ca[0]) - cx;
        let dy = f64::from(atom.ca[1]) - cy;
        let dz = f64::from(atom.ca[2]) - cz;
        g[0][0] += dx * dx;
        g[0][1] += dx * dy;
        g[0][2] += dx * dz;
        g[1][1] += dy * dy;
        g[1][2] += dy * dz;
        g[2][2] += dz * dz;
    }
    let inv_n = 1.0 / n_f;
    g[0][0] *= inv_n;
    g[0][1] *= inv_n;
    g[0][2] *= inv_n;
    g[1][0] = g[0][1];
    g[1][1] *= inv_n;
    g[1][2] *= inv_n;
    g[2][0] = g[0][2];
    g[2][1] = g[1][2];
    g[2][2] *= inv_n;

    // INV-3D-FIBRIL-PLANARITY-1: reject single-layer planar cross-beta amyloid fibril rungs and
    // 1D extended rods BEFORE the `lr_frac >= 0.20` shortcut.
    let Some([lambda_1, _, lambda_3]) = sym3x3_eigenvalues_desc(g) else {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    };
    let lambda_1 = lambda_1.max(0.0);
    let lambda_3 = lambda_3.max(0.0);
    if lambda_1 <= GYRATION_DEGENERATE_LAMBDA_MAX {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    }
    let sigma_3 = lambda_3.sqrt();
    let flatness_ratio = (lambda_3 / lambda_1).sqrt();
    if sigma_3 < NON_GLOBULAR_MIN_SEMI_AXIS_A && flatness_ratio < NON_GLOBULAR_MIN_FLATNESS_RATIO {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    }

    let lr_frac = (lr_hits as f64) / n_f;
    if lr_frac < NON_GLOBULAR_STRICT_LR_CONTACT_FLOOR {
        return Some(GlobularFoldAuthority::NonGlobularExtended);
    }
    if lr_frac >= NON_GLOBULAR_MAX_LR_CONTACT_FRAC {
        return Some(GlobularFoldAuthority::GlobularCompact);
    }

    let rg = (g[0][0] + g[1][1] + g[2][2]).max(0.0).sqrt();
    let rg_flory_ratio = rg / n_f.cbrt();
    Some(if rg_flory_ratio > NON_GLOBULAR_FLORY_RG_RATIO_MIN {
        GlobularFoldAuthority::NonGlobularExtended
    } else {
        GlobularFoldAuthority::GlobularCompact
    })
}

/// Classifies the 3D globular fold authority (`GlobularCompact` vs. `NonGlobularExtended`) of a
/// structure using its quality track, experimental B-factor Z-scores, and precomputed long-range
/// $C_\alpha$ contact mask (`INV-3D-FIBRIL-PLANARITY-1`, `INV-D2-SERP-APPLICABILITY-5`).
#[must_use]
pub fn classify_3d_globular_fold_authority(
    atoms0: &[BackboneResidueAtoms],
    quality: PerResidue3dQuality<'_>,
    exp_z: Option<&[f32]>,
    lr_atom_mask: &[bool],
) -> GlobularFoldAuthority {
    let is_unannotated = matches!(quality, PerResidue3dQuality::Unannotated);
    if !is_unannotated
        && let Some(structured_verdict) =
            evaluate_subset_fold_authority(atoms0, lr_atom_mask, |idx| {
                quality.is_globular_structured_at(exp_z, idx)
            })
    {
        return structured_verdict;
    }
    evaluate_subset_fold_authority(atoms0, lr_atom_mask, |_| true)
        .unwrap_or(GlobularFoldAuthority::GlobularCompact)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom_at(ca: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1], ca[2]],
            ca,
            c: [ca[0] + 1.2, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
            cb: [ca[0], ca[1] + 1.5, ca[2]],
        }
    }

    #[test]
    fn fold_authority_distinguishes_globular_extended_planar_and_short_peptides() {
        // 1. Compact 3D sphere of 40 atoms with high LR contacts -> GlobularCompact
        let globular: Vec<BackboneResidueAtoms> = (0..40)
            .map(|i| {
                let t = i as f32 * 0.75;
                let z = (i as f32 - 20.0) * 0.35;
                atom_at([6.0 * t.cos(), 6.0 * t.sin(), z])
            })
            .collect();
        let lr_all = vec![true; 40];
        assert_eq!(
            classify_3d_globular_fold_authority(
                &globular,
                PerResidue3dQuality::Unannotated,
                None,
                &lr_all
            ),
            GlobularFoldAuthority::GlobularCompact
        );

        // 2. Extended 1D rod of 40 atoms with zero LR contacts -> NonGlobularExtended
        let rod: Vec<BackboneResidueAtoms> = (0..40)
            .map(|i| atom_at([i as f32 * 3.8, 0.0, 0.0]))
            .collect();
        let lr_none = vec![false; 40];
        assert_eq!(
            classify_3d_globular_fold_authority(
                &rod,
                PerResidue3dQuality::Unannotated,
                None,
                &lr_none
            ),
            GlobularFoldAuthority::NonGlobularExtended
        );

        // 3. Planar cross-beta fibril rung (z == 0, even with high LR contacts) -> NonGlobularExtended
        let planar: Vec<BackboneResidueAtoms> = (0..40)
            .map(|i| {
                let x = (i % 20) as f32 * 3.5;
                let y = (i / 20) as f32 * 5.0;
                atom_at([x, y, 0.0])
            })
            .collect();
        assert_eq!(
            classify_3d_globular_fold_authority(
                &planar,
                PerResidue3dQuality::Unannotated,
                None,
                &lr_all
            ),
            GlobularFoldAuthority::NonGlobularExtended
        );

        // 4. Short peptide (< 30 aa) defaults to GlobularCompact
        let short: Vec<BackboneResidueAtoms> = (0..15)
            .map(|i| atom_at([i as f32 * 3.8, 0.0, 0.0]))
            .collect();
        assert_eq!(
            classify_3d_globular_fold_authority(
                &short,
                PerResidue3dQuality::Unannotated,
                None,
                &[false; 15]
            ),
            GlobularFoldAuthority::GlobularCompact
        );
    }
}
