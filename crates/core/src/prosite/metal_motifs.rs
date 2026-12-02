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

#[inline]
fn spacer_has_non_cys(residues: &[Residue], start: usize, end: usize) -> bool {
    residues
        .get(start..end)
        .is_some_and(|w| w.iter().any(|&r| r != Residue::C))
}

#[inline]
fn matches_three_ligand_fes_core(
    residues: &[Residue],
    i: usize,
    first_his_allowed: bool,
    gap1: usize,
    gap2: usize,
) -> bool {
    let c2 = i + gap1 + 1;
    let c3 = c2 + gap2 + 1;
    let Some(&first) = residues.get(i) else {
        return false;
    };
    let first_ok = first == Residue::C || (first_his_allowed && first == Residue::H);
    first_ok
        && residues.get(c2) == Some(&Residue::C)
        && residues.get(c3) == Some(&Residue::C)
        && spacer_has_non_cys(residues, i + 1, c2)
        && spacer_has_non_cys(residues, c2 + 1, c3)
}

#[inline]
fn matches_rieske_2fe2s_at(residues: &[Residue], i: usize) -> bool {
    if residues.get(i) != Some(&Residue::C)
        || residues.get(i + 1) == Some(&Residue::C)
        || residues.get(i + 2) != Some(&Residue::H)
    {
        return false;
    }
    for mid_gap in 15usize..=17 {
        let c2 = i + 3 + mid_gap;
        let h2 = c2 + 3;
        if residues.get(c2) == Some(&Residue::C)
            && residues.get(h2) == Some(&Residue::H)
            && spacer_has_non_cys(residues, i + 3, c2)
            && spacer_has_non_cys(residues, c2 + 1, h2)
        {
            return true;
        }
    }
    false
}

/// Single-pass, zero-allocation $O(L)$ detector for canonical iron-sulfur cluster Cys/His
/// coordination signatures (`AUDIT-KI-09`, `INV-KI09-FES-LIGATION-GATE-1`; Beinert, Holm &
/// Münck 1997 *Science* 277:653; Meyer 2008 *JBIC* 13:157; PROSITE `PS00197`/`PS00198`/
/// `PS00551`/`PS00764`/`PS00814`; `PF04055`; `PF04879`):
/// 1. `C-x(2)-C-x(2)-C` (bacterial cubane `[4Fe-4S]`/`[3Fe-4S]` ferredoxin core, `PS00198`)
/// 2. `[CH]-x(2,3)-C-x(3)-C` (molybdopterin oxidoreductase `PS00551`, `FdnG`/`FdhF`/`NapA`/`NarG`)
/// 3. `C-x(3)-C-x(2)-C` (Radical SAM `[4Fe-4S]` `PF04055`)
/// 4. `C-x(4)-C-x(2)-C` (plant `[2Fe-2S]` ferredoxin `PS00197` & `NifQ` `[Mo-3Fe-4S]`)
/// 5. `C-x(5)-C-x(2)-C` (adrenodoxin/vertebrate `[2Fe-2S]` `PS00814` `ADX`)
/// 6. `C-x(6)-C-x(2)-C-x(5)-C` (Endonuclease III / `MutY` / Nth `[4Fe-4S]` `PS00764`)
/// 7. `C-x-H-x(15,17)-C-x(2)-H` (Rieske `[2Fe-2S]` 2Cys-2His cluster)
///
/// Every interior spacer window MUST contain at least one non-`Cys` residue, deterministically
/// rejecting poly-Cys homopolymers (`C*80`) while preserving native Fe-S motifs with an
/// incidental `Cys` inside a spacer (e.g., `SDHB_ECOLI`, `UCRI_HUMAN`).
#[must_use]
pub fn has_canonical_fe_s_ligation_motif(residues: &[Residue]) -> bool {
    if residues.len() < 7 {
        return false;
    }
    for (i, &res) in residues.iter().enumerate() {
        if res == Residue::H {
            if matches_three_ligand_fes_core(residues, i, true, 2, 3)
                || matches_three_ligand_fes_core(residues, i, true, 3, 3)
            {
                return true;
            }
            continue;
        }
        if res != Residue::C {
            continue;
        }
        if matches_three_ligand_fes_core(residues, i, false, 2, 2)
            || matches_three_ligand_fes_core(residues, i, false, 2, 3)
            || matches_three_ligand_fes_core(residues, i, false, 3, 3)
            || matches_three_ligand_fes_core(residues, i, false, 3, 2)
            || matches_three_ligand_fes_core(residues, i, false, 4, 2)
            || matches_three_ligand_fes_core(residues, i, false, 5, 2)
            || (matches_three_ligand_fes_core(residues, i, false, 6, 2)
                && residues.get(i + 16) == Some(&Residue::C)
                && spacer_has_non_cys(residues, i + 11, i + 16))
            || matches_rieske_2fe2s_at(residues, i)
        {
            return true;
        }
    }
    false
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

    #[test]
    fn canonical_fe_s_ligation_motif_covers_all_seven_families_and_rejects_tora_and_polycys() {
        for (label, seq) in [
            ("bacterial_4fe4s_cx2cx2c", "MKTAYCIACGACVAAAPIL"),
            ("fdng_ps00551_cx2cx3c", "MKTAYCTYCSVGCAAAPIL"),
            ("narg_ps00551_hx3cx3c", "MKTAYHGVNCTGSCAAAPIL"),
            ("radical_sam_cx3cx2c", "MKTAYCNLRCDYCAAAPIL"),
            ("plant_2fe2s_cx4cx2c", "MKTAYSCAGACSTCAGAPIL"),
            ("adrenodoxin_ps00814_cx5cx2c", "MKTAYCEGTLACSTCHPIL"),
            ("endoiii_ps00764_cx6cx2cx5c", "MKTAYCVLVRGCKACAPQGLCPIL"),
            ("rieske_2fe2s", "MKTAYCTHLGCVVPIGAGDFGGWFCPCHGSQ"),
            ("sdhb_internal_cys_spacer", "MKTAYCIECGACVACP"),
        ] {
            assert!(
                has_canonical_fe_s_ligation_motif(&parse(seq)),
                "Expected canonical Fe-S motif match for {label} ({seq})"
            );
        }

        let poly_cys_80 = "C".repeat(80);
        for (label, seq) in [
            ("empty", ""),
            ("short_6aa", "CAACAA"),
            ("poly_cys_80", poly_cys_80.as_str()),
            (
                "isolated_trx_cxxc",
                "MVKQIESKTAFQEALDAAGDKLVVVDFSATWCGPCKMIKPFFHSLSEKY",
            ),
            (
                "tora_spaced_cys",
                "MNNNDLFQASRRRFLAQLGGLTVAGMLGPSLLTPRRATAAQAATDAVISKEGILTGSHWGCAATDAVISKEGILTGSHWGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAC",
            ),
        ] {
            assert!(
                !has_canonical_fe_s_ligation_motif(&parse(seq)),
                "Must NOT match canonical Fe-S motif for {label}"
            );
        }
    }
}
