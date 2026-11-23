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
/// (`>= 6` Cys across `>= 4` `C-x(0,2)-C` knuckles within a `<= 45 aa` window at `>= 25%` local Cys
/// density; Blindauer & Leszczyszyn 2010), merging overlapping qualifying cages cleanly.
///
/// Every candidate cage is strictly knuckle-bounded on both ends (`C-x(0,2)-C`) and scans downward
/// from the maximal `< 45 aa` reach so adding an unrelated downstream cysteine in a neighboring
/// domain can neither dilute/erase a valid cage nor contaminate `[start_0based, end_0based_excl)`.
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
    let mut max_hi = 0usize;
    for lo_idx in 0..all_cys.len() {
        let start = all_cys[lo_idx];
        // Require the cage window to start on a `C-x(0,2)-C` knuckle so isolated upstream thiols
        // are never pulled into a metallothionein cage.
        if lo_idx + 1 >= all_cys.len() || all_cys[lo_idx + 1] - start > THIOLATE_KNUCKLE_MAX_DELTA {
            continue;
        }
        if max_hi < lo_idx {
            max_hi = lo_idx;
        }
        while max_hi + 1 < all_cys.len() && all_cys[max_hi + 1] - start < DENSE_CAGE_MAX_WINDOW_AA {
            max_hi += 1;
        }
        let min_hi = lo_idx + DENSE_CAGE_MIN_CYS - 1;
        if max_hi < min_hi {
            continue;
        }
        // Scan downward from `max_hi` to the largest knuckle-bounded `hi >= min_hi` meeting the
        // knuckle and density thresholds, guaranteeing strict monotonicity and cross-domain isolation.
        for hi in (min_hi..=max_hi).rev() {
            if all_cys[hi] - all_cys[hi - 1] > THIOLATE_KNUCKLE_MAX_DELTA {
                continue;
            }
            let slice = &all_cys[lo_idx..=hi];
            let cys_count = slice.len();
            let end_excl = all_cys[hi] + 1;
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
                break;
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

        // Monotonicity & cross-domain isolation: appending an isolated downstream Cys 20 aa after
        // the canonical 9-Cys MT2A beta-domain must neither erase the [4..29) cage nor pull the
        // isolated Cys into the cage window.
        let mt2a_beta_solo = parse("MDPNCSCAAGDSCTCAGSCKCKECKCTSCK");
        let solo_cages = detect_dense_cys_thiolate_cages(&mt2a_beta_solo);
        assert_eq!(solo_cages.len(), 1);
        assert_eq!(solo_cages[0].start_0based, 4);
        assert_eq!(solo_cages[0].end_0based_excl, 29);
        assert_eq!(solo_cages[0].cys_count, 9);

        let mt2a_beta_fused = parse("MDPNCSCAAGDSCTCAGSCKCKECKCTSCKAAAAAAAAAAAAAAAAAACAAA");
        let fused_cages = detect_dense_cys_thiolate_cages(&mt2a_beta_fused);
        assert_eq!(
            fused_cages, solo_cages,
            "Isolated downstream Cys 20 aa away must neither erase nor contaminate MT2A beta cage"
        );

        // Dense 11-Cys MT2A alpha-domain fused to an isolated downstream Cys 16 aa away must also
        // exclude the downstream Cys from the returned cage span.
        let mt2a_alpha_fused = parse("KSCCSCCPVGCAKCAQGCICKGASDKCSCCAAAAAAAAAAAAAAAAACAA");
        let alpha_cages = detect_dense_cys_thiolate_cages(&mt2a_alpha_fused);
        assert_eq!(alpha_cages.len(), 1);
        assert_eq!(alpha_cages[0].cys_count, 11);
        assert!(
            alpha_cages[0].end_0based_excl <= 32,
            "Isolated downstream Cys must not contaminate MT2A alpha cage: {alpha_cages:?}"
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
