//! `State3Di` Structural Alphabet Extractor (`pvault_3d::state3di`).
//!
//! Architecture & Invariants://! - Residue index `r in [0..L_i)` of sequence `S_i` maps 1-to-1 to index `r` of its `State3Di`
//!   structural string (`S0..=S19` + `Unknown`).
//! - Computes virtual interaction centers from `(N_r, Ca_r, C_r, Cb_r)` and classifies each
//!   residue's local 3D interaction geometry with its nearest tertiary neighbor into one of the 20
//!   canonical `State3Di` structural states.

use crate::nerf::{BackboneResidueAtoms, dist_sq, dot, normalize, sub};
use pvault_core::types::State3Di;

/// Squared Euclidean distance cutoff (`6.5 Å * 6.5 Å = 42.25 Å²`) separating close-range (`0`)
/// and medium-range (`1`) virtual-center contacts (`sqrt(d2) >= 6.5 <=> d2 >= 42.25`).
const VIRTUAL_CENTER_CONTACT_CUTOFF_SQ: f32 = 42.25;

/// Nearest tertiary virtual interaction partner (`|i - j| >= 2`) for a residue.
#[derive(Copy, Clone, Debug, PartialEq)]
struct NearestVirtualPartner {
    partner_idx: u32,
    dist_sq: f32,
}

impl NearestVirtualPartner {
    const NONE: Self = Self {
        partner_idx: u32::MAX,
        dist_sq: f32::MAX,
    };

    #[inline]
    const fn partner_index(self) -> Option<usize> {
        if self.partner_idx == u32::MAX {
            None
        } else {
            Some(self.partner_idx as usize)
        }
    }

    #[inline]
    fn record_if_closer(&mut self, candidate_idx: u32, d2: f32) {
        if d2 < self.dist_sq {
            self.dist_sq = d2;
            self.partner_idx = candidate_idx;
        }
    }
}

/// Extracts a 1-to-1 `Vec<State3Di>` structural alphabet string (`len == atoms.len()`)
/// from a protein's `BackboneResidueAtoms`.
#[must_use]
pub fn extract_3di_sequence(atoms: &[BackboneResidueAtoms]) -> Vec<State3Di> {
    let n = atoms.len();
    if n < 3 {
        return vec![State3Di::Unknown; n];
    }

    // 1. Compute virtual interaction centers (V_r) for each residue
    let virtual_centers: Vec<[f32; 3]> = atoms
        .iter()
        .map(|a| {
            // Virtual center shifted along Ca -> Cb vector (or Ca for Gly)
            let d = sub(a.cb, a.ca);
            [
                a.ca[0] + 1.5 * d[0],
                a.ca[1] + 1.5 * d[1],
                a.ca[2] + 1.5 * d[2],
            ]
        })
        .collect();

    // 2. Symmetric upper-triangle search (`j in (i + 2)..n`):
    // Because dist_sq(V_i, V_j) == dist_sq(V_j, V_i) and pairs (i, j) are visited in strictly
    // ascending index order, strict `<` updates preserve exact tie-breaking (lowest partner index j).
    let mut nearest_partners = vec![NearestVirtualPartner::NONE; n];
    for i in 0..n.saturating_sub(2) {
        let vi = virtual_centers[i];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "protein chain length n fits well within u32"
        )]
        let i_u32 = i as u32;
        for j in (i + 2)..n {
            let d2 = dist_sq(vi, virtual_centers[j]);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "protein chain length n fits well within u32"
            )]
            let j_u32 = j as u32;
            nearest_partners[i].record_if_closer(j_u32, d2);
            nearest_partners[j].record_if_closer(i_u32, d2);
        }
    }

    let mut out = Vec::with_capacity(n);
    out.push(State3Di::Unknown);

    // 3. Reuse consecutive backbone step unit vectors: u1(i) == u2(i - 1).
    let mut u1 = normalize(sub(atoms[1].ca, atoms[0].ca));
    for i in 1..(n - 1) {
        let u2 = normalize(sub(atoms[i + 1].ca, atoms[i].ca));
        let partner = nearest_partners[i];
        let Some(j) = partner.partner_index() else {
            out.push(State3Di::Unknown);
            u1 = u2;
            continue;
        };

        let u3 = normalize(sub(atoms[j].ca, atoms[i].ca));

        let cos_12 = dot(u1, u2).clamp(-1.0, 1.0); // local backbone curvature (-1..1)
        let cos_13 = dot(u1, u3).clamp(-1.0, 1.0); // tertiary partner direction (-1..1)

        // Partition the (cos_12, cos_13, dist_sq) feature space into 20 deterministic 3Di centroids (S0..=S19)
        let curv_bin = usize::from(cos_12 >= 0.35); // 0..2 (extended/sheet vs helical/turn)
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "cos_13 is clamped to [-1.0, 1.0], so ((cos_13 + 1.0) * 2.5).floor() is in [0.0, 5.0]"
        )]
        let dir_bin = (((cos_13 + 1.0) * 2.5).floor() as usize).min(4); // 0..5
        let dist_bin = usize::from(partner.dist_sq >= VIRTUAL_CENTER_CONTACT_CUTOFF_SQ); // 0..2 (close contact vs medium range)

        let state_idx = (curv_bin * 10 + dir_bin * 2 + dist_bin).min(19);
        out.push(State3Di::ALL[state_idx]);
        u1 = u2;
    }

    out.push(State3Di::Unknown);
    out
}
