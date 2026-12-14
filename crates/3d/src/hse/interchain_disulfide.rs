//! Inter-Chain 3D Covalent Disulfide Geometry (`INV-D3-INTERCHAIN-DISULFIDE-1`).
//!
//! Evaluates covalent `Cys A ↔ Cys B` bridges across paired experimental biological-assembly
//! chains already transformed into a common 3D coordinate frame using Engh & Huber (1991) /
//! Petersen et al. (1999) `SG–SG` (`[1.70..=2.55] Å` direct, `[1.50..=2.95] Å` convergent fallback
//! with `CB–SG–SG` bond-angle and `χ3` dihedral validation) and `Cβ–Cβ` (`<= 4.50 Å`) covalent bond
//! physics behind a linear `7.50 Å` AABB prefilter.

use super::cys_metal::{DisulfidePairingPass, IndexedCys};
use super::disulfide_geom::{
    CryoEmTwilightPolicy, CysPairGeometryVerdict, CysPairSeparation, DisulfidePairRankKey,
    evaluate_cys_pair_geometry,
};
use super::dto::DISULFIDE_SG_CA_MAX_A;
use super::is_mask_set;
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use crate::sidechain::{frame_has_authentic_sidechain_chis, try_reconstruct_cys_sg_from_frame};
use pvault_core::types::Residue;

/// Cohesive borrowed per-chain descriptor for [`mark_interchain_3d_disulfide_pair`]
/// (`INV-D3-INTERCHAIN-DISULFIDE-1`).
///
/// Both partner chains supply construct-overlaid `residues`, optional `chi_frame` with
/// `native_residues` (so engineered `Cys` mutations never reuse native template `SG` torsions),
/// and optional `exclude_mask` marking unmapped/excised template atoms so truncated partners
/// never ghost-pair.
#[derive(Copy, Clone, Debug)]
pub struct InterchainDisulfideChainInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub residues: &'a [Residue],
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
    pub native_residues: Option<&'a [Residue]>,
    pub exclude_mask: Option<&'a [bool]>,
}

fn collect_interchain_cys(
    chain: &InterchainDisulfideChainInput<'_>,
    mask_len: usize,
) -> Vec<IndexedCys> {
    let len = chain.atoms.len().min(chain.residues.len()).min(mask_len);
    let chi_frame = chain
        .chi_frame
        .filter(|f| frame_has_authentic_sidechain_chis(f, chain.atoms.len()));
    (0..len)
        .filter(|&i| chain.residues[i] == Residue::C && !is_mask_set(chain.exclude_mask, i))
        .map(|i| {
            let native_is_cys = chain
                .native_residues
                .is_none_or(|nat| nat.get(i).copied() == Some(Residue::C));
            let sg = if native_is_cys {
                chi_frame.and_then(|f| {
                    try_reconstruct_cys_sg_from_frame(&chain.atoms[i], f, chain.atoms.len(), i)
                })
            } else {
                None
            };
            IndexedCys { atom_idx: i, sg }
        })
        .collect()
}

fn cys_aabb_bounds(atoms: &[BackboneResidueAtoms], entries: &[IndexedCys]) -> ([f32; 3], [f32; 3]) {
    let mut min_pt = [f32::INFINITY; 3];
    let mut max_pt = [f32::NEG_INFINITY; 3];
    for e in entries {
        let ca = atoms[e.atom_idx].ca;
        if ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite() {
            for k in 0..3 {
                min_pt[k] = min_pt[k].min(ca[k]);
                max_pt[k] = max_pt[k].max(ca[k]);
            }
        }
    }
    (min_pt, max_pt)
}

/// Detects covalent inter-chain `Cys A ↔ Cys B` disulfide bridges between two paired experimental
/// complex chains already transformed into a common biological-assembly coordinate frame
/// (`INV-D3-INTERCHAIN-DISULFIDE-1`, Engh & Huber 1991; Petersen et al. 1999).
///
/// Uses a two-pass greedy 1-to-1 matching (`SgVerifiedOnly` then `AllRemaining` C-beta fallback)
/// behind a linear `7.50 Å` AABB prefilter, OR'ing matched atom indices into
/// `mask_a` and `mask_b`. Returns the number of matched inter-chain disulfide pairs.
pub fn mark_interchain_3d_disulfide_pair(
    chain_a: &InterchainDisulfideChainInput<'_>,
    chain_b: &InterchainDisulfideChainInput<'_>,
    mask_a: &mut [bool],
    mask_b: &mut [bool],
) -> usize {
    let cys_a = collect_interchain_cys(chain_a, mask_a.len());
    let cys_b = collect_interchain_cys(chain_b, mask_b.len());
    if cys_a.is_empty() || cys_b.is_empty() {
        return 0;
    }

    let (b_min, b_max) = cys_aabb_bounds(chain_b.atoms, &cys_b);
    let pad = DISULFIDE_SG_CA_MAX_A;
    let mut used_a = vec![false; cys_a.len()];
    let mut used_b = vec![false; cys_b.len()];
    let mut matched_pairs = 0usize;
    let mut candidates: Vec<(DisulfidePairRankKey, usize, usize)> = Vec::new();

    for pass in [
        DisulfidePairingPass::SgBacked,
        DisulfidePairingPass::AllRemaining,
    ] {
        candidates.clear();
        for (ia, &a) in cys_a.iter().enumerate() {
            if used_a[ia] || (pass == DisulfidePairingPass::SgBacked && a.sg.is_none()) {
                continue;
            }
            let ca = chain_a.atoms[a.atom_idx].ca;
            if !ca[0].is_finite()
                || !ca[1].is_finite()
                || !ca[2].is_finite()
                || ca[0] < b_min[0] - pad
                || ca[0] > b_max[0] + pad
                || ca[1] < b_min[1] - pad
                || ca[1] > b_max[1] + pad
                || ca[2] < b_min[2] - pad
                || ca[2] > b_max[2] + pad
            {
                continue;
            }
            for (ib, &b) in cys_b.iter().enumerate() {
                if used_b[ib] || (pass == DisulfidePairingPass::SgBacked && b.sg.is_none()) {
                    continue;
                }
                if let CysPairGeometryVerdict::VerifiedDisulfide(geom) = evaluate_cys_pair_geometry(
                    &chain_a.atoms[a.atom_idx],
                    &chain_b.atoms[b.atom_idx],
                    a.sg,
                    b.sg,
                    CysPairSeparation::Interchain,
                    CryoEmTwilightPolicy::StrictCutoffOnly,
                ) {
                    candidates.push((geom.rank_key(), ia, ib));
                }
            }
        }
        candidates.sort_by(|x, y| {
            x.0.cmp(&y.0)
                .then_with(|| cys_a[x.1].atom_idx.cmp(&cys_a[y.1].atom_idx))
                .then_with(|| cys_b[x.2].atom_idx.cmp(&cys_b[y.2].atom_idx))
        });
        for &(_, ia, ib) in &candidates {
            if !used_a[ia] && !used_b[ib] {
                used_a[ia] = true;
                used_b[ib] = true;
                mask_a[cys_a[ia].atom_idx] = true;
                mask_b[cys_b[ib].atom_idx] = true;
                matched_pairs += 1;
            }
        }
    }

    matched_pairs
}
