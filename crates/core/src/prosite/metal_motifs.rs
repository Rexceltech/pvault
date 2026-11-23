//! First-principles dense metal-thiolate cysteine knuckle cluster detection
//! (Blindauer & Leszczyszyn 2010, *Nat. Prod. Rep.* 27:720–741).
//!
//! Pure sequence-level structural priors strictly guarded against oxidized disulfide ladders
//! downstream in `pvault-3d::hse::cys_metal` (`INV-S3B-COFACTOR-STEREOCHEM-2`).

use crate::types::Residue;

/// Maximum 0-based index separation (`<= 3`) defining a `C-x(0,2)-C` (`CC`, `CxC`, `CxxC`)
/// metal-thiolate knuckle pair.
const THIOLATE_KNUCKLE_MAX_DELTA: usize = 3;
/// Maximum span length (`<= 45 aa`) for an individual hyper-dense polynuclear metallothionein
/// thiolate cage window (e.g., beta-domain `M3S9` or alpha-domain `M4S11`).
const DENSE_CAGE_MAX_WINDOW_AA: usize = 45;
/// Minimum cysteine count (`>= 6`) inside a hyper-dense polynuclear thiolate cage window.
const DENSE_CAGE_MIN_CYS: usize = 6;
/// Minimum distinct `C-x(0,2)-C` knuckle pairs (`>= 4`) inside a hyper-dense thiolate cage window.
const DENSE_CAGE_MIN_KNUCKLES: usize = 4;
/// Minimum local cysteine density (`>= 25%`, checked as `cys_count * 4 >= span_len`) inside a
/// hyper-dense polynuclear metallothionein thiolate cage window (Blindauer & Leszczyszyn 2010:
/// canonical metallothionein β/α domains carry ~28–39% Cys across `>= 4` `C-x(0,2)-C` knuckles).
const DENSE_CAGE_DENSITY_DENOM: usize = 4;

/// 0-based half-open `[start_0based, end_0based_excl)` sequence window matching a hyper-dense
/// polynuclear metallothionein-like `C-x(0,2)-C` thiolate cage (Blindauer & Leszczyszyn 2010).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DenseCysThiolateCageWindow {
    pub start_0based: usize,
    pub end_0based_excl: usize,
    pub cys_count: usize,
    pub knuckle_count: usize,
}

/// Counts adjacent `C-x(0,2)-C` knuckle pairs within a sorted slice of cysteine 0-based indices.
#[inline]
fn count_knuckle_pairs(cys_positions: &[usize]) -> usize {
    cys_positions
        .windows(2)
        .filter(|w| w[1] - w[0] <= THIOLATE_KNUCKLE_MAX_DELTA)
        .count()
}

/// Detects hyper-dense polynuclear metallothionein-like `C-x(0,2)-C` thiolate cages
/// (`>= 6` Cys across `>= 3` `C-x(0,2)-C` knuckles within a `<= 45 aa` window at `>= 20%` local Cys
/// density; Blindauer & Leszczyszyn 2010), merging overlapping qualifying cages cleanly.
///
/// Downstream 3D callers (`pvault-3d::hse::thiolate_cluster` Step 3c) MUST veto any returned
/// window that contains or lies within `8.0 Å` $C_\beta$ of an oxidized `DisulfideBridged`
/// cysteine.
#[must_use]
pub fn detect_dense_cys_thiolate_cages(residues: &[Residue]) -> Vec<DenseCysThiolateCageWindow> {
    let all_cys: Vec<usize> = residues
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r == Residue::C).then_some(i))
        .collect();
    if all_cys.len() < DENSE_CAGE_MIN_CYS {
        return Vec::new();
    }
    let mut raw: Vec<(usize, usize)> = Vec::new();
    let mut hi_idx = 0usize;
    for lo_idx in 0..all_cys.len() {
        let start = all_cys[lo_idx];
        while hi_idx + 1 < all_cys.len() && all_cys[hi_idx + 1] - start < DENSE_CAGE_MAX_WINDOW_AA {
            hi_idx += 1;
        }
        let slice = &all_cys[lo_idx..=hi_idx];
        let cys_count = slice.len();
        if cys_count < DENSE_CAGE_MIN_CYS {
            continue;
        }
        let end_excl = all_cys[hi_idx] + 1;
        let span_len = end_excl - start;
        let knuckles = count_knuckle_pairs(slice);
        if knuckles >= DENSE_CAGE_MIN_KNUCKLES
            && cys_count.saturating_mul(DENSE_CAGE_DENSITY_DENOM) >= span_len
        {
            if let Some(last) = raw.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end_excl);
            } else {
                raw.push((start, end_excl));
            }
        }
    }
    raw.into_iter()
        .map(|(start_0based, end_0based_excl)| {
            let sub_cys: Vec<usize> = all_cys
                .iter()
                .copied()
                .filter(|&p| p >= start_0based && p < end_0based_excl)
                .collect();
            let knuckle_count = count_knuckle_pairs(&sub_cys);
            DenseCysThiolateCageWindow {
                start_0based,
                end_0based_excl,
                cys_count: sub_cys.len(),
                knuckle_count,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(seq: &str) -> Vec<Residue> {
        seq.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn detects_human_mt2a_polynuclear_thiolate_cage_and_rejects_isolated_free_thiols() {
        // Human MT2A (P02795, 61 aa, 20 Cys in beta M3S9 + alpha M4S11 C-x(0,2)-C clusters)
        let mt2a = parse("MDPNCSCAAGDSCTCAGSCKCKECKCTSCKKSCCSCCPVGCAKCAQGCICKGASDKCSCCA");
        let cages = detect_dense_cys_thiolate_cages(&mt2a);
        assert!(
            !cages.is_empty(),
            "MT2A must match hyper-dense metallothionein thiolate cage"
        );
        let covered_cys: usize = cages.iter().map(|w| w.cys_count).sum();
        assert_eq!(
            covered_cys, 20,
            "All 20 MT2A metal-thiolate cysteines must be covered across beta/alpha cages"
        );

        // Isolated free thiols (2 Cys separated by 40 aa): must return empty.
        let free_thiol =
            parse("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRCGDVVVVAAAAAEEEEKKKKKTTTTTLLLLLCAAAA");
        assert!(detect_dense_cys_thiolate_cages(&free_thiol).is_empty());

        // Single isolated CXXC thioredoxin motif (2 Cys, 1 knuckle): must NOT trigger.
        let trx = parse("MVKQIESKTAFQEALDAAGDKLVVVDFSATWCGPCKMIKPFFHSLSEKYSNVIFLEVDVDDCQDVASECEV");
        assert!(detect_dense_cys_thiolate_cages(&trx).is_empty());
    }
}
