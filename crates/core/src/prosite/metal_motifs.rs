//! First-principles dense metal-thiolate cysteine knuckle cluster detection
//! (Blindauer & Leszczyszyn 2010, *Nat. Prod. Rep.* 27:720–741).
//!
//! Pure sequence-level structural priors strictly guarded against oxidized disulfide ladders
//! downstream in `pvault-3d::hse::cys_metal` (`INV-S3B-COFACTOR-STEREOCHEM-2`).

use super::catalog::COMPILED_CATALOG_MOTIFS;
use super::catalog_data::CURATED_MOTIFS;
use super::evaluator::PrositePattern;
use crate::biophysics::AaComposition;
use crate::types::Residue;
use serde::{Deserialize, Serialize};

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

/// Closed stoichiometric coordination class for curated structural metal clusters (`INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalClusterStoichiometry {
    /// Mononuclear/cubane 3-protein-ligand cluster (`radical_sam_cxxxcyyc`: `(1, 2)` `Cys`).
    Mononuclear3 = 1,
    /// Mononuclear/cubane symmetric 4-ligand cluster (`(2, 2)` non-vicinal `{Cys, His}`).
    Mononuclear4Symmetric = 2,
    /// Heterometallic asymmetric 4-ligand cluster (`nifq_mofes`: `(3, 1)` `{Cys, His, Cys}` + `Cys`).
    Mononuclear4Asymmetric3Plus1 = 3,
    /// Cross-braced binuclear `2 x Zn2+` cage (`ring_finger_c3hc4`, `phd_zinc_finger`).
    Binuclear8 = 4,
}

const _: () = assert!(core::mem::size_of::<Option<MetalClusterStoichiometry>>() == 1);

/// Curated multi-knuckle ($\ge 3$-ligand) structural metal-chelation motif match with grammar-exact
/// candidate donor sets and 1D-disambiguated N-knuckle and C-knuckle `{Cys, His}` coordinating positions
/// (`INV-WAVE4-CORE-ANCHOR-UNION-1`, `INV-WAVE4-APO-METAL-CYS-MASK-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralMetalMotifSpan {
    pub motif_id: &'static str,
    pub stoichiometry: MetalClusterStoichiometry,
    pub start_pos: u16,
    pub end_pos: u16,
    pub n_knuckle_ligands: Vec<u16>,
    pub c_knuckle_ligands: Vec<u16>,
    pub n_knuckle_candidates: Vec<u16>,
    pub c_knuckle_candidates: Vec<u16>,
}

impl StructuralMetalMotifSpan {
    /// Returns `true` iff this motif coordinates a cross-braced binuclear `2 x Zn2+` cage (`RING` / `PHD`).
    #[inline]
    #[must_use]
    pub const fn is_binuclear(&self) -> bool {
        matches!(self.stoichiometry, MetalClusterStoichiometry::Binuclear8)
    }

    /// Iterates all 1-based `{Cys, His}` 1D-disambiguated coordinating positions across both knuckles.
    pub fn all_ligands(&self) -> impl Iterator<Item = u16> + '_ {
        self.n_knuckle_ligands
            .iter()
            .copied()
            .chain(self.c_knuckle_ligands.iter().copied())
    }

    /// Returns `true` iff `hex = [c1, c2, c3, c4, h5, c6]` (1-based) satisfies the exact
    /// `phd_zinc_finger` (`C-x(1,2)-C-x(8,21)-C-x(2,4)-C-x(4,5)-H-x(2)-C`) residue-type and spacing grammar.
    #[must_use]
    pub fn is_valid_phd_hexad(residues: &[Residue], hex: [u16; 6]) -> bool {
        let [c1, c2, c3, c4, h5, c6] = hex;
        if c1 == 0 || usize::from(c6) > residues.len() {
            return false;
        }
        let r = |p: u16| residues[usize::from(p - 1)];
        r(c1) == Residue::C
            && r(c2) == Residue::C
            && r(c3) == Residue::C
            && r(c4) == Residue::C
            && r(h5) == Residue::H
            && r(c6) == Residue::C
            && (2..=3).contains(&c2.saturating_sub(c1))
            && (9..=22).contains(&c3.saturating_sub(c2))
            && (3..=5).contains(&c4.saturating_sub(c3))
            && (5..=6).contains(&h5.saturating_sub(c4))
            && c6.saturating_sub(h5) == 3
    }

    /// Returns `true` iff `tet = [c1, h2, c3, c4]` (1-based) satisfies the exact `nifq_mofes`
    /// (`C-[DE]-x-[DE]-x-H-x(3,5)-C-x(13,24)-C` with `>= 2` basic `R/K` loop residues) grammar.
    #[must_use]
    pub fn is_valid_nifq_tetrad(residues: &[Residue], tet: [u16; 4]) -> bool {
        let [c1, h2, c3, c4] = tet;
        if c1 == 0 || usize::from(c4) > residues.len() {
            return false;
        }
        let i0 = usize::from(c1 - 1);
        let c3_0 = usize::from(c3 - 1);
        let c4_0 = usize::from(c4 - 1);
        if i0 + 5 >= residues.len()
            || residues[i0] != Residue::C
            || !matches!(residues[i0 + 1], Residue::D | Residue::E)
            || !matches!(residues[i0 + 3], Residue::D | Residue::E)
            || residues[i0 + 5] != Residue::H
            || h2 != c1.saturating_add(5)
            || !(4..=6).contains(&c3.saturating_sub(h2))
            || residues[c3_0] != Residue::C
            || !(14..=25).contains(&c4.saturating_sub(c3))
            || residues[c4_0] != Residue::C
        {
            return false;
        }
        residues[(c3_0 + 1)..c4_0]
            .iter()
            .filter(|&&res| matches!(res, Residue::R | Residue::K))
            .count()
            >= 2
    }
}

const MULTI_KNUCKLE_STRUCTURAL_METAL_IDS: [&str; 10] = [
    "gata_zinc_finger",
    "zinc_finger_c2h2",
    "ring_finger_c3hc4",
    "phd_zinc_finger",
    "nuclear_receptor_c4",
    "radical_sam_cxxxcyyc",
    "fe2s2_ferredoxin",
    "fe4s4_ferredoxin",
    "rieske_2fe2s",
    "rubredoxin_fe_c4",
];

struct RawMetalCandidateSpan {
    motif_id: &'static str,
    stoichiometry: MetalClusterStoichiometry,
    start_pos: u16,
    end_pos: u16,
    n_cands: Vec<u16>,
    c_cands: Vec<u16>,
}

fn collect_masked_positions_filtered<F>(
    residues: &[Residue],
    mask: &[bool],
    start_1based: u16,
    end_1based: u16,
    keep: F,
) -> Vec<u16>
where
    F: Fn(Residue) -> bool,
{
    if start_1based == 0 || end_1based < start_1based {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(6);
    for pos in start_1based..=end_1based {
        let idx = usize::from(pos - 1);
        if mask.get(idx).copied().unwrap_or(false) && residues.get(idx).copied().is_some_and(&keep)
        {
            out.push(pos);
        }
    }
    out
}

struct MetalSpanScratch<'a> {
    residues: &'a [Residue],
    n_mask_buf: &'a mut [bool],
    c_mask_buf: &'a mut [bool],
}

impl MetalSpanScratch<'_> {
    fn probe_variable_knuckle_tokens(
        &mut self,
        compiled: &PrositePattern,
        s: u16,
        e: u16,
        n_tokens: core::ops::Range<usize>,
        c_tokens: core::ops::Range<usize>,
    ) {
        let s0 = usize::from(s - 1);
        let e0 = usize::from(e);
        self.n_mask_buf[s0..e0].fill(false);
        self.c_mask_buf[s0..e0].fill(false);
        for s_cand in s..=s.saturating_add(6).min(e) {
            let _ = compiled.mark_exact_token_range_match_positions(
                self.residues,
                s_cand,
                e,
                n_tokens.clone(),
                self.n_mask_buf,
            );
            let _ = compiled.mark_exact_token_range_match_positions(
                self.residues,
                s_cand,
                e,
                c_tokens.clone(),
                self.c_mask_buf,
            );
        }
    }
}

#[derive(Copy, Clone)]
enum KnuckleCLigandFilter {
    CysOnly,
    HisOnly,
    CysOrHis,
}

impl KnuckleCLigandFilter {
    #[inline]
    const fn matches(self, r: Residue) -> bool {
        match self {
            Self::CysOnly => matches!(r, Residue::C),
            Self::HisOnly => matches!(r, Residue::H),
            Self::CysOrHis => matches!(r, Residue::C | Residue::H),
        }
    }
}

fn extract_variable_knuckle_metal_candidates(
    id: &'static str,
    compiled: &PrositePattern,
    s: u16,
    e: u16,
    scratch: &mut MetalSpanScratch<'_>,
) -> Option<(MetalClusterStoichiometry, Vec<u16>, Vec<u16>)> {
    let (stoich, n_tokens, c_tokens, c_filter) = match id {
        "gata_zinc_finger" => (
            MetalClusterStoichiometry::Mononuclear4Symmetric,
            0..3,
            4..7,
            KnuckleCLigandFilter::CysOnly,
        ),
        "zinc_finger_c2h2" => (
            MetalClusterStoichiometry::Mononuclear4Symmetric,
            0..3,
            6..9,
            KnuckleCLigandFilter::HisOnly,
        ),
        "phd_zinc_finger" => (
            MetalClusterStoichiometry::Binuclear8,
            0..3,
            4..11,
            KnuckleCLigandFilter::CysOrHis,
        ),
        _ => return None,
    };
    scratch.probe_variable_knuckle_tokens(compiled, s, e, n_tokens, c_tokens);
    let n_cands =
        collect_masked_positions_filtered(scratch.residues, scratch.n_mask_buf, s, e, |r| {
            r == Residue::C
        });
    let c_cands =
        collect_masked_positions_filtered(scratch.residues, scratch.c_mask_buf, s, e, |r| {
            c_filter.matches(r)
        });
    Some((stoich, n_cands, c_cands))
}

fn extract_per_span_metal_candidates(
    id: &'static str,
    compiled: &PrositePattern,
    s: u16,
    e: u16,
    scratch: &mut MetalSpanScratch<'_>,
) -> Option<RawMetalCandidateSpan> {
    let (stoichiometry, n_cands, c_cands) = match id {
        "radical_sam_cxxxcyyc" => (
            MetalClusterStoichiometry::Mononuclear3,
            vec![s],
            vec![s.saturating_add(4), e],
        ),
        "fe2s2_ferredoxin" => (
            MetalClusterStoichiometry::Mononuclear3,
            vec![s],
            vec![s.saturating_add(5), e],
        ),
        "fe4s4_ferredoxin" => (
            MetalClusterStoichiometry::Mononuclear4Symmetric,
            vec![s, s.saturating_add(3)],
            vec![s.saturating_add(6), s.saturating_add(10)],
        ),
        "rieske_2fe2s" => (
            MetalClusterStoichiometry::Mononuclear4Symmetric,
            vec![s, s.saturating_add(2)],
            vec![e.saturating_sub(3), e],
        ),
        "nuclear_receptor_c4" | "rubredoxin_fe_c4" => (
            MetalClusterStoichiometry::Mononuclear4Symmetric,
            vec![s, s.saturating_add(3)],
            vec![e.saturating_sub(3), e],
        ),
        "ring_finger_c3hc4" => (
            MetalClusterStoichiometry::Binuclear8,
            vec![s, s.saturating_add(2)],
            vec![s.saturating_add(5), s.saturating_add(8)],
        ),
        _ => extract_variable_knuckle_metal_candidates(id, compiled, s, e, scratch)?,
    };
    if n_cands.is_empty() || c_cands.is_empty() {
        return None;
    }
    Some(RawMetalCandidateSpan {
        motif_id: id,
        stoichiometry,
        start_pos: s,
        end_pos: e,
        n_cands,
        c_cands,
    })
}

fn sorted_slices_intersect(a: &[u16], b: &[u16]) -> bool {
    a.iter().any(|x| b.binary_search(x).is_ok())
}

fn merge_sorted_unique(dst: &mut Vec<u16>, src: &[u16]) {
    dst.extend_from_slice(src);
    dst.sort_unstable();
    dst.dedup();
}

fn merge_same_side_overlapping_metal_spans(
    raw: Vec<RawMetalCandidateSpan>,
) -> Vec<RawMetalCandidateSpan> {
    let mut merged: Vec<RawMetalCandidateSpan> = Vec::with_capacity(raw.len());
    for cand in raw {
        if let Some(existing) = merged.iter_mut().find(|m| {
            m.motif_id == cand.motif_id
                && (sorted_slices_intersect(&m.n_cands, &cand.n_cands)
                    || sorted_slices_intersect(&m.c_cands, &cand.c_cands))
        }) {
            existing.start_pos = existing.start_pos.min(cand.start_pos);
            existing.end_pos = existing.end_pos.max(cand.end_pos);
            merge_sorted_unique(&mut existing.n_cands, &cand.n_cands);
            merge_sorted_unique(&mut existing.c_cands, &cand.c_cands);
        } else {
            merged.push(cand);
        }
    }
    merged
}

fn pick_canonical_non_vicinal_pair(
    cands: &[u16],
    min_pos: u16,
    preferred_gap: u16,
) -> Option<[u16; 2]> {
    let mut best: Option<(u16, [u16; 2])> = None;
    for (i, &a) in cands.iter().enumerate() {
        if a < min_pos {
            continue;
        }
        for &b in &cands[(i + 1)..] {
            if b.saturating_sub(a) < 2 {
                continue;
            }
            let gap_err = b.saturating_sub(a).abs_diff(preferred_gap);
            match best {
                None => best = Some((gap_err, [a, b])),
                Some((best_err, _)) if gap_err < best_err => best = Some((gap_err, [a, b])),
                _ => {}
            }
        }
    }
    best.map(|(_, pair)| pair)
}

fn disambiguate_1d_metal_span(
    residues: &[Residue],
    raw: RawMetalCandidateSpan,
) -> Option<StructuralMetalMotifSpan> {
    let (n_knuckle_ligands, c_knuckle_ligands) = match raw.stoichiometry {
        MetalClusterStoichiometry::Mononuclear3 => {
            if raw.n_cands.len() != 1 || raw.c_cands.len() < 2 {
                return None;
            }
            let c_pair =
                pick_canonical_non_vicinal_pair(&raw.c_cands, raw.n_cands[0].saturating_add(2), 3)?;
            (vec![raw.n_cands[0]], c_pair.to_vec())
        }
        MetalClusterStoichiometry::Mononuclear4Symmetric => {
            let c_pref_gap = if raw.motif_id == "zinc_finger_c2h2" {
                4
            } else {
                3
            };
            let n_pair = pick_canonical_non_vicinal_pair(&raw.n_cands, 1, 3)?;
            let c_pair = pick_canonical_non_vicinal_pair(
                &raw.c_cands,
                n_pair[1].saturating_add(2),
                c_pref_gap,
            )?;
            (n_pair.to_vec(), c_pair.to_vec())
        }
        MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1 => {
            if raw.n_cands.len() < 3 || raw.c_cands.is_empty() {
                return None;
            }
            let c1 = raw.n_cands[0];
            let h2 = raw.n_cands[1];
            let mut chosen: Option<([u16; 3], u16)> = None;
            'nifq_search: for &c3 in &raw.n_cands[2..] {
                for &c4 in &raw.c_cands {
                    if StructuralMetalMotifSpan::is_valid_nifq_tetrad(residues, [c1, h2, c3, c4]) {
                        chosen = Some(([c1, h2, c3], c4));
                        break 'nifq_search;
                    }
                }
            }
            let (n3, c4) = chosen?;
            (n3.to_vec(), vec![c4])
        }
        MetalClusterStoichiometry::Binuclear8 => {
            if raw.motif_id == "ring_finger_c3hc4" {
                let n_pair = pick_canonical_non_vicinal_pair(&raw.n_cands, 1, 2)?;
                let c_pair =
                    pick_canonical_non_vicinal_pair(&raw.c_cands, n_pair[1].saturating_add(2), 3)?;
                (n_pair.to_vec(), c_pair.to_vec())
            } else {
                let mut best_hex: Option<(u16, [u16; 6])> = None;
                for (i1, &c1) in raw.n_cands.iter().enumerate() {
                    for &c2 in &raw.n_cands[(i1 + 1)..] {
                        for (i3, &c3) in raw.c_cands.iter().enumerate() {
                            for (i4, &c4) in raw.c_cands[(i3 + 1)..].iter().enumerate() {
                                for (i5, &h5) in raw.c_cands[(i3 + 1 + i4 + 1)..].iter().enumerate()
                                {
                                    for &c6 in &raw.c_cands[(i3 + 1 + i4 + 1 + i5 + 1)..] {
                                        let hex = [c1, c2, c3, c4, h5, c6];
                                        if !StructuralMetalMotifSpan::is_valid_phd_hexad(
                                            residues, hex,
                                        ) {
                                            continue;
                                        }
                                        let gap_err = c2
                                            .saturating_sub(c1)
                                            .abs_diff(3)
                                            .saturating_add(c4.saturating_sub(c3).abs_diff(3));
                                        if best_hex.is_none_or(|(be, _)| gap_err < be) {
                                            best_hex = Some((gap_err, hex));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let (_, [c1, c2, c3, c4, h5, c6]) = best_hex?;
                (vec![c1, c2], vec![c3, c4, h5, c6])
            }
        }
    };
    Some(StructuralMetalMotifSpan {
        motif_id: raw.motif_id,
        stoichiometry: raw.stoichiometry,
        start_pos: raw.start_pos,
        end_pos: raw.end_pos,
        n_knuckle_ligands,
        c_knuckle_ligands,
        n_knuckle_candidates: raw.n_cands,
        c_knuckle_candidates: raw.c_cands,
    })
}

/// Scans `residues` against all 11 curated structural metal-coordination motifs (`K = 3` for
/// Radical-SAM `CxxxCxxC`, `K = 4` for mononuclear/cubane/NifQ cages, and binuclear `RING`/`PHD`),
/// extracting grammar-exact donor positions per span *before* merging overlapping same-side knuckles
/// and applying deterministic non-vicinal 1D canonical disambiguation.
#[must_use]
pub fn extract_curated_structural_metal_clusters(
    residues: &[Residue],
) -> Vec<StructuralMetalMotifSpan> {
    if residues.len() < 8 {
        return Vec::new();
    }
    let comp = AaComposition::from_residues(residues);
    let counts = comp.canonical_counts();
    let cys = counts[Residue::C.as_usize()];
    let his = counts[Residue::H.as_usize()];
    if cys < 2 || cys.saturating_add(his) < 3 {
        return Vec::new();
    }

    let mut raw_spans = Vec::new();
    let mut n_mask_buf = vec![false; residues.len()];
    let mut c_mask_buf = vec![false; residues.len()];
    let mut scratch = MetalSpanScratch {
        residues,
        n_mask_buf: &mut n_mask_buf,
        c_mask_buf: &mut c_mask_buf,
    };

    for item in COMPILED_CATALOG_MOTIFS.iter().take(CURATED_MOTIFS.len()) {
        let id = item.meta.handle_id;
        if !MULTI_KNUCKLE_STRUCTURAL_METAL_IDS.contains(&id) {
            continue;
        }
        if residues.len() < item.compiled.min_len()
            || !item.compiled.composition_bounds().is_satisfied_by(&comp)
        {
            continue;
        }
        for span in item.compiled.find_all_distinct_spans(residues) {
            if let Some(cand) = extract_per_span_metal_candidates(
                id,
                &item.compiled,
                span.start_pos.get(),
                span.end_pos.get(),
                &mut scratch,
            ) {
                raw_spans.push(cand);
            }
        }
    }
    if cys >= 3 && his >= 1 {
        append_nifq_mofes_raw_candidates(residues, &mut raw_spans);
    }

    merge_same_side_overlapping_metal_spans(raw_spans)
        .into_iter()
        .filter_map(|raw| disambiguate_1d_metal_span(residues, raw))
        .collect()
}

/// Detects the canonical `PF08892` `NifQ` `[Mo-3Fe-4S]` cluster-binding motif
/// (`C-[DE]-x-[DE]-x-H-x(3,5)-C-x(13,24)-C` with $\ge 2$ molybdate-coordinating basic `R/K`
/// residues in the C-terminal loop; Hernandez et al., *PNAS* 2008) without altering the
/// fixed 89-entry `CURATED_MOTIFS` table (`INV-NAMED-MOTIF-CATALOG`).
fn append_nifq_mofes_raw_candidates(residues: &[Residue], out: &mut Vec<RawMetalCandidateSpan>) {
    let n = residues.len();
    if n < 24 {
        return;
    }
    let mut c2_cands: Vec<u16> = Vec::new();
    let mut c3_cands: Vec<u16> = Vec::new();
    let mut n_cands: Vec<u16> = Vec::new();
    for i in 0..n.saturating_sub(23) {
        if residues[i] != Residue::C
            || !matches!(residues[i + 1], Residue::D | Residue::E)
            || !matches!(residues[i + 3], Residue::D | Residue::E)
            || residues[i + 5] != Residue::H
        {
            continue;
        }
        let (Ok(s_1b), Ok(h_1b)) = (u16::try_from(i + 1), u16::try_from(i + 6)) else {
            continue;
        };
        c2_cands.clear();
        c3_cands.clear();
        let mut max_end = s_1b;
        let c2_hi = (i + 11).min(n.saturating_sub(15));
        for c2 in (i + 9)..=c2_hi {
            if residues[c2] != Residue::C {
                continue;
            }
            let Ok(c2_1b) = u16::try_from(c2 + 1) else {
                continue;
            };
            let c3_lo = c2 + 14;
            let c3_hi = (c2 + 25).min(n - 1);
            if c3_lo > c3_hi {
                continue;
            }
            let mut any_c3 = false;
            for c3 in c3_lo..=c3_hi {
                let Ok(c3_1b) = u16::try_from(c3 + 1) else {
                    continue;
                };
                if StructuralMetalMotifSpan::is_valid_nifq_tetrad(
                    residues,
                    [s_1b, h_1b, c2_1b, c3_1b],
                ) {
                    any_c3 = true;
                    max_end = max_end.max(c3_1b);
                    if !c3_cands.contains(&c3_1b) {
                        c3_cands.push(c3_1b);
                    }
                }
            }
            if any_c3 {
                c2_cands.push(c2_1b);
            }
        }
        if !c2_cands.is_empty() && !c3_cands.is_empty() {
            c3_cands.sort_unstable();
            n_cands.clear();
            n_cands.push(s_1b);
            n_cands.push(h_1b);
            n_cands.extend_from_slice(&c2_cands);
            out.push(RawMetalCandidateSpan {
                motif_id: "nifq_mofes",
                stoichiometry: MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1,
                start_pos: s_1b,
                end_pos: max_end,
                n_cands: n_cands.clone(),
                c_cands: c3_cands.clone(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_helpers::parse_seq_lossy as parse;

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
