//! `CaBlockAabb`-Accelerated 3D Long-Range Tertiary Contact Anchoring (`RM-116` Wave 6).
//!
//! Computes $O(L)$-expected spatial neighborhood predicates over reconstructed backbone
//! `C_alpha` traces without $O(L^2)$ unpruned pairwise distance loops.

use super::dto::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};
use super::exposure::{accumulate_hse_and_coord_8a_unmapped, build_hse_frames};
use super::is_mask_set;
use crate::nerf::{BackboneResidueAtoms, dist_sq};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_core::types::{PolymerGapRun, canonicalize_polymer_gap_runs, polymer_sep_slice};

/// Returns a per-atom boolean mask (`len == atoms.len()`) marking structured (non-disordered,
/// non-mobile) atoms that form at least one long-range tertiary $C_\alpha - C_\alpha$ contact
/// strictly closer than `cutoff_a` Angstroms ($d_{C_\alpha}(i, j) < \text{cutoff\_a}$) at
/// polymer sequence separation $\ge \text{min\_seq\_sep}$ (`|i - j| >= 12` for auto-crop anchoring).
///
/// Residues flagged as low-confidence/mobile by [`PerResidue3dQuality::is_mobile_or_disordered_at`]
/// (`PredictedPlddt < 50` or mobile crystal loop `z > 3.5 && B >= 80.0 Å²`) cannot serve as
/// either endpoint of a tertiary anchor contact, preventing `AlphaFold2` floating spaghetti tails
/// from self-anchoring or collision-anchoring against the folded domain while preserving packed
/// moderate-confidence (`50 <= pLDDT < 70`), crystallographic, and NMR loops.
#[must_use]
pub fn compute_long_range_ca_contact_mask(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    quality_track: PerResidue3dQuality<'_>,
    min_seq_sep: usize,
    cutoff_a: f32,
) -> Vec<bool> {
    let n = atoms.len();
    let mut anchored = vec![false; n];
    if n < 2 || cutoff_a <= 0.0 || !cutoff_a.is_finite() {
        return anchored;
    }
    let cutoff_sq = cutoff_a * cutoff_a;
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let gaps = canon_gaps.as_ref();
    let exp_z = match quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let structured: Vec<bool> = (0..n)
        .map(|idx| {
            atoms[idx].ca.iter().all(|c| c.is_finite())
                && quality_track.is_structured_at(exp_z.as_deref(), idx)
        })
        .collect();

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            if !structured[i] {
                continue;
            }
            let ca_i = atoms[i].ca;
            for j in (i + 1)..n {
                if structured[j]
                    && polymer_sep_slice(gaps, i, j) >= min_seq_sep
                    && dist_sq(ca_i, atoms[j].ca) < cutoff_sq
                {
                    anchored[i] = true;
                    anchored[j] = true;
                }
            }
        }
        return anchored;
    }

    let ca_blocks = CaBlockAabb::from_points_with(atoms, |a| a.ca);
    for i in 0..n {
        if !structured[i] {
            continue;
        }
        let ca_i = atoms[i].ca;
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(ca_i) >= cutoff_sq {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            if polymer_sep_slice(gaps, i, j_end.saturating_sub(1)) < min_seq_sep {
                continue;
            }
            for j in j_start..j_end {
                if structured[j]
                    && polymer_sep_slice(gaps, i, j) >= min_seq_sep
                    && dist_sq(ca_i, atoms[j].ca) < cutoff_sq
                {
                    anchored[i] = true;
                    anchored[j] = true;
                }
            }
        }
    }
    anchored
}

/// Computes per-residue Hamelryck (2005) $10.0\text{ \AA}$ upper-hemisphere $C_\alpha$ neighbor
/// counts (`hse_up`) in a single `CaBlockAabb`-pruned upper-triangle pass with zero entropy,
/// Moran's $I$, or hotspot DTO allocations (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[must_use]
pub fn compute_hse_up_counts(atoms: &[BackboneResidueAtoms]) -> Vec<u8> {
    if atoms.is_empty() {
        return Vec::new();
    }
    let mut frames = build_hse_frames(atoms);
    accumulate_hse_and_coord_8a_unmapped(&mut frames);
    frames.into_iter().map(|f| f.up).collect()
}

/// Builds the canonical per-atom [`pvault_core::epistasis::SiteFusionReliability`] track (`4 B/atom`,
/// aligned 1:1 with `atoms`) from 3D `HSE-up` burial, modality-pure [`PerResidue3dQuality`],
/// and an optional atom-indexed transmembrane helix mask (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[must_use]
pub fn build_site_fusion_reliability_track(
    atoms: &[BackboneResidueAtoms],
    quality: PerResidue3dQuality<'_>,
    tm_atom_mask: Option<&[bool]>,
) -> Vec<pvault_core::epistasis::SiteFusionReliability> {
    use pvault_core::epistasis::{
        SiteFusionReliability, SiteMembraneContext, SiteStructuralConfidence,
    };

    let n = atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let hse_up = compute_hse_up_counts(atoms);
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };

    (0..n)
        .map(|idx| {
            let confidence = match quality {
                PerResidue3dQuality::Unannotated => SiteStructuralConfidence::ExperimentalOrdered,
                PerResidue3dQuality::PredictedPlddt(ps) => {
                    let raw_q = ps.get(idx).copied().unwrap_or(u8::MAX);
                    SiteStructuralConfidence::PredictedPlddt(raw_q)
                }
                PerResidue3dQuality::ExperimentalHalfBFactor(_) => {
                    if quality.is_mobile_or_disordered_at(exp_z.as_deref(), idx) {
                        SiteStructuralConfidence::ExperimentalMobile
                    } else {
                        SiteStructuralConfidence::ExperimentalOrdered
                    }
                }
            };
            let membrane = if is_mask_set(tm_atom_mask, idx) {
                SiteMembraneContext::TransmembraneHelix
            } else {
                SiteMembraneContext::Soluble
            };
            SiteFusionReliability {
                hse_up: hse_up[idx],
                confidence,
                membrane,
            }
        })
        .collect()
}
