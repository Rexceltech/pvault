//! 13-State Graph-Disjoint Partial-Label CRF Bitmask Builder & Path-Satisfiability Verifier
//! (`INV-TOPO-CRF-SATISFIABLE-1`).

use crate::types::{CoarseTaxonomy, TopoProteinClass, crf_state};
use crate::uniprot_tsv::{ParsedIntramemFt, ParsedTopoDomFt, TopoDomSide};

/// Inclusive 1-based TM/OMP span (`1 <= start_1based <= end_1based <= seq_len`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Span1Based {
    pub start_1based: u16,
    pub end_1based: u16,
}

/// Optional N-terminal sorting peptide annotation feeding [`build_crf_label_masks`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SortingPrefixSpec {
    /// Exact CRF state bit (`SEC_SPI`, `SEC_SPII`, `TAT`, `MTP`, or `CTP`).
    pub state_bit: u16,
    /// Exact 1-based cleavage end residue (`None` when uncertain `1..?`).
    pub exact_end_1based: Option<u16>,
}

/// Policy controlling non-TM background masking on membrane records (`D4 P2-3`, `RM-194`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SilverSlabNonTmPolicy {
    /// Keep all observed non-TM positions strictly supervised as loop states
    /// (mandatory for `Gold269` and `SilverNonRule`, and legacy v2 controls).
    StrictLoop,
    /// Widen unannotated observed non-TM residues at distance `>= min_boundary_dist_aa`
    /// from detected TM/strand boundaries to topology-disjoint partial wildcards
    /// (`ALPHA_WILDCARD_MASK` for `AlphaTM`; `OMP_WILDCARD_MASK` inside the barrel domain
    /// `[first_strand_start .. last_strand_end)` for `BetaOMP`).
    PartialWildcard { min_boundary_dist_aa: u8 },
    /// `RM-194` `GoldMemProtMd` interfacial headgroup collar policy
    /// (`INV-TOPO-V4-MEMPROTMD-AND-NAG-1`): `MemProtMD` `postprocess_contacts` spans report
    /// only the inner ~20 Å lipid acyl-tail core (`median -9 aa` for `AlphaTM`, `-4 aa` for
    /// `BetaOMP` vs. ~30 Å phosphate-to-phosphate bilayer spans). Keeps core residues strictly
    /// supervised as `TM` and deep observed loops strictly supervised as `Loop`, while widening
    /// observed loop residues within `collar_aa` of each core span edge to a topology-disjoint
    /// partial wildcard (`existing_loop_mask | adjacent_span_tm_mask`), stopping at core spans,
    /// unobserved gaps, sorting prefixes, or protected covalent `NAG` anchor positions.
    HeadgroupCollar { collar_aa: u8 },
}

impl SilverSlabNonTmPolicy {
    /// Default v3 `SilverSlab3d` partial masking policy (`>= 3 aa` from detected TM boundaries).
    pub const DEFAULT_V3: Self = Self::PartialWildcard {
        min_boundary_dist_aa: 3,
    };
    /// Default `RM-194` `GoldMemProtMd` headgroup-interface collar for `AlphaTM` (`±5 aa`).
    pub const MEMPROTMD_ALPHA_COLLAR: Self = Self::HeadgroupCollar { collar_aa: 5 };
    /// Default `RM-194` `GoldMemProtMd` headgroup-interface collar for `BetaOMP` (`±3 aa`).
    pub const MEMPROTMD_BETA_COLLAR: Self = Self::HeadgroupCollar { collar_aa: 3 };
}

/// Input specification for constructing a verified 13-state partial-label CRF mask vector.
#[derive(Clone, Debug)]
pub struct CrfMaskBuildSpec<'a> {
    pub seq_len: usize,
    pub primary_class: TopoProteinClass,
    pub coarse_tax: CoarseTaxonomy,
    /// Verified (`Gold269` / `SilverNonRule` / `SilverLipoboxMotif` / `SilverTatSprot`) N-terminal sorting prefix.
    pub verified_sorting: Option<SortingPrefixSpec>,
    /// True when the protein has a rule-only (`ECO:0000255`/`256`/`259`) `SIGNAL`/`TRANSIT` feature
    /// and no verified sorting prefix — triggers Anti-SP-Poisoning N-terminal marginalization.
    pub has_rule_only_sorting: bool,
    /// Confirmed TM/OMP spans (sorted, non-overlapping) from Swiss-Prot or `RM-177` 3D slab.
    pub tm_spans: &'a [Span1Based],
    /// Non-rule `TOPO_DOM` annotations (empty for unoriented / slab-only chains).
    pub topo_doms: &'a [ParsedTopoDomFt],
    /// Non-rule `INTRAMEM` re-entrant loop spans.
    pub intramems: &'a [ParsedIntramemFt],
    /// Per-residue `RM-177` slab observability mask (`Some(slice)` for `SilverSlab3d`, `None` for Swiss-Prot).
    /// Residues with `slab_observed[i] == false` receive partial-label wildcards (`Loop | TM*`).
    pub slab_observed: Option<&'a [bool]>,
    /// Policy for unannotated observed non-TM regions on `SilverSlab3d` / `GoldMemProtMd` records.
    pub silver_slab_non_tm_policy: SilverSlabNonTmPolicy,
    /// Exact 1-based loop anchor positions (e.g., covalent `NAG` glycosylation sites) that MUST
    /// never be widened into a `HeadgroupCollar` (also terminating outward collar propagation).
    pub protected_loop_positions_1based: &'a [u16],
    /// Minimum contiguous `AlphaTM` duration enforced by the semi-Markov CRF (`1` = first-order, `10` = v3).
    pub min_tm_duration_aa: u8,
}

/// Outcome of building a 13-state CRF label mask vector.
#[derive(Clone, Debug)]
pub struct CrfMaskBuildResult {
    pub label_masks: Vec<u16>,
    pub has_oriented_topo_dom: bool,
    pub n_term_sorting_marginalized: bool,
    pub adjacent_tm_junctions_relaxed: usize,
}

/// Verifies in $O(L \cdot 13^2)$ time that `masks` admits at least one legal start-to-end path
/// under the canonical 13-state graph-disjoint CRF transition grammar (`INV-TOPO-CRF-SATISFIABLE-1`).
#[must_use]
pub fn verify_label_mask_satisfiable(masks: &[u16]) -> bool {
    verify_label_mask_satisfiable_with_min_tm_duration(masks, 1)
}

/// Verifies that `masks` admits at least one legal start-to-end path under the canonical 13-state
/// graph-disjoint semi-Markov CRF grammar with minimum contiguous `AlphaTM` duration
/// `min_tm_duration_aa` (`1..=32`, `INV-TOPO-V3-CRF-DURATION-AND-EUK-BALANCE-1`).
#[must_use]
pub fn verify_label_mask_satisfiable_with_min_tm_duration(
    masks: &[u16],
    min_tm_duration_aa: usize,
) -> bool {
    if masks.is_empty() || min_tm_duration_aa == 0 || min_tm_duration_aa > 32 {
        return false;
    }
    if min_tm_duration_aa == 1 {
        return verify_label_mask_satisfiable_d1(masks);
    }
    let first = masks[0];
    if first == 0 || (first & !crf_state::ALL_VALID_MASK) != 0 {
        return false;
    }
    let alpha_tm_bits = crf_state::ALPHA_TM_IN_TO_OUT | crf_state::ALPHA_TM_OUT_TO_IN;
    let start_allowed = first & crf_state::LEGAL_START_MASK;
    let mut reach_non_tm = start_allowed & !alpha_tm_bits;
    let mut reach_tm9: u64 = u64::from((start_allowed & crf_state::ALPHA_TM_IN_TO_OUT) != 0);
    let mut reach_tm10: u64 = u64::from((start_allowed & crf_state::ALPHA_TM_OUT_TO_IN) != 0);
    if reach_non_tm == 0 && reach_tm9 == 0 && reach_tm10 == 0 {
        return false;
    }

    let full_bit = 1u64 << (min_tm_duration_aa - 1);
    let step_mask = (1u64 << min_tm_duration_aa) - 1;
    for &mask in &masks[1..] {
        if mask == 0 || (mask & !crf_state::ALL_VALID_MASK) != 0 {
            return false;
        }
        let tm9_complete = (reach_tm9 & full_bit) != 0;
        let tm10_complete = (reach_tm10 & full_bit) != 0;
        let eff_prev = reach_non_tm
            | if tm9_complete {
                crf_state::ALPHA_TM_IN_TO_OUT
            } else {
                0
            }
            | if tm10_complete {
                crf_state::ALPHA_TM_OUT_TO_IN
            } else {
                0
            };

        let mut next_from_base = 0u16;
        let mut next_from_non_tm = 0u16;
        for (u, &adj) in crf_state::NEXT_STATES.iter().enumerate() {
            let bit = 1u16 << u;
            if (eff_prev & bit) != 0 {
                next_from_base |= adj;
            }
            if (reach_non_tm & bit) != 0 {
                next_from_non_tm |= adj;
            }
        }

        let next_non_tm = next_from_base & !alpha_tm_bits & mask;
        let mut next_tm9 = ((reach_tm9 << 1) & step_mask) | if tm9_complete { full_bit } else { 0 };
        if (next_from_non_tm & crf_state::ALPHA_TM_IN_TO_OUT) != 0 {
            next_tm9 |= 1;
        }
        if (mask & crf_state::ALPHA_TM_IN_TO_OUT) == 0 {
            next_tm9 = 0;
        }

        let mut next_tm10 =
            ((reach_tm10 << 1) & step_mask) | if tm10_complete { full_bit } else { 0 };
        if (next_from_non_tm & crf_state::ALPHA_TM_OUT_TO_IN) != 0 {
            next_tm10 |= 1;
        }
        if (mask & crf_state::ALPHA_TM_OUT_TO_IN) == 0 {
            next_tm10 = 0;
        }

        reach_non_tm = next_non_tm;
        reach_tm9 = next_tm9;
        reach_tm10 = next_tm10;
        if reach_non_tm == 0 && reach_tm9 == 0 && reach_tm10 == 0 {
            return false;
        }
    }

    let eff_end = reach_non_tm
        | if (reach_tm9 & full_bit) != 0 {
            crf_state::ALPHA_TM_IN_TO_OUT
        } else {
            0
        }
        | if (reach_tm10 & full_bit) != 0 {
            crf_state::ALPHA_TM_OUT_TO_IN
        } else {
            0
        };
    (eff_end & crf_state::LEGAL_END_MASK) != 0
}

fn verify_label_mask_satisfiable_d1(masks: &[u16]) -> bool {
    let first = masks[0];
    if first == 0 || (first & !crf_state::ALL_VALID_MASK) != 0 {
        return false;
    }
    let mut reachable = first & crf_state::LEGAL_START_MASK;
    if reachable == 0 {
        return false;
    }
    for &mask in &masks[1..] {
        if mask == 0 || (mask & !crf_state::ALL_VALID_MASK) != 0 {
            return false;
        }
        let mut next_reach = 0u16;
        for (u, &adj) in crf_state::NEXT_STATES.iter().enumerate() {
            if (reachable & (1u16 << u)) != 0 {
                next_reach |= adj;
            }
        }
        reachable = next_reach & mask;
        if reachable == 0 {
            return false;
        }
    }
    (reachable & crf_state::LEGAL_END_MASK) != 0
}

/// Returns the taxonomy- and subgraph-compatible sorting states for Anti-SP-Poisoning N-terminal
/// marginalization (`INV-TOPO-CRF-SATISFIABLE-1`).
#[inline]
#[must_use]
pub const fn compatible_sorting_states(
    primary_class: TopoProteinClass,
    coarse_tax: CoarseTaxonomy,
) -> u16 {
    match primary_class {
        TopoProteinClass::BetaOmp => crf_state::SEC_SPI,
        TopoProteinClass::AlphaTm => match coarse_tax {
            CoarseTaxonomy::Euk => crf_state::SEC_SPI | crf_state::MTP | crf_state::CTP,
            CoarseTaxonomy::Bac | CoarseTaxonomy::Arc => {
                crf_state::SEC_SPI | crf_state::SEC_SPII | crf_state::TAT
            }
            CoarseTaxonomy::Unknown => {
                crf_state::SEC_SPI
                    | crf_state::SEC_SPII
                    | crf_state::TAT
                    | crf_state::MTP
                    | crf_state::CTP
            }
        },
        _ => 0,
    }
}

/// Partial-label wildcard over all 8 mature non-sorting states
/// (`Inside | Outside | AlphaTM* | OmpPeriplasm | OmpOutside | BetaOMP*`), used for
/// partial-label gold `SP+TM` admission (`INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1`).
pub const ANY_MATURE_MASK: u16 = crf_state::LEGAL_END_MASK;

/// Builds a verified, path-satisfiable partial-label gold `SP+TM` CRF mask vector
/// (`INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1`): supervises `0..cleavage_end_1based` strictly with
/// gold `Sec/SPI` and masks `cleavage_end_1based..seq_len` as [`ANY_MATURE_MASK`] (`0` `ECO:0000255`
/// TM boundaries). Returns `None` if `cleavage_end_1based` is out of bounds or unsatisfiable.
#[must_use]
pub fn build_partial_gold_sp_tm_masks(
    seq_len: usize,
    cleavage_end_1based: u16,
    min_tm_duration_aa: u8,
) -> Option<Vec<u16>> {
    let cs = usize::from(cleavage_end_1based);
    if seq_len < 2 || cs == 0 || cs >= seq_len {
        return None;
    }
    let mut masks = vec![ANY_MATURE_MASK; seq_len];
    for slot in &mut masks[..cs] {
        *slot = crf_state::SEC_SPI;
    }
    let min_d = usize::from(min_tm_duration_aa.max(1));
    if !verify_label_mask_satisfiable_with_min_tm_duration(&masks, min_d) {
        return None;
    }
    Some(masks)
}

/// Builds a verified, path-satisfiable 13-state CRF `label_mask_u16` sequence.
/// Returns `None` if no legal CRF path exists even after graceful conflict relaxation.
#[must_use]
pub fn build_crf_label_masks(spec: &CrfMaskBuildSpec<'_>) -> Option<CrfMaskBuildResult> {
    let len = spec.seq_len;
    if len == 0 {
        return None;
    }
    match spec.primary_class {
        TopoProteinClass::Globular => Some(CrfMaskBuildResult {
            label_masks: vec![crf_state::INSIDE; len],
            has_oriented_topo_dom: false,
            n_term_sorting_marginalized: false,
            adjacent_tm_junctions_relaxed: 0,
        }),
        TopoProteinClass::SecSpi
        | TopoProteinClass::SecSpii
        | TopoProteinClass::Tat
        | TopoProteinClass::Mtp
        | TopoProteinClass::Ctp => build_soluble_sorting_masks(spec),
        TopoProteinClass::AlphaTm => build_membrane_masks(spec, false),
        TopoProteinClass::BetaOmp => build_membrane_masks(spec, true),
    }
}

fn build_soluble_sorting_masks(spec: &CrfMaskBuildSpec<'_>) -> Option<CrfMaskBuildResult> {
    let len = spec.seq_len;
    let sorting = spec.verified_sorting?;
    let mature_mask = match spec.primary_class {
        TopoProteinClass::SecSpi | TopoProteinClass::SecSpii | TopoProteinClass::Tat => {
            crf_state::OUTSIDE
        }
        TopoProteinClass::Mtp | TopoProteinClass::Ctp => {
            // Bipartite mitochondrial/chloroplast soluble proteins may reside in matrix/stroma
            // (`Inside`) or IMS/thylakoid lumen (`Outside`); default soluble target is `Inside`.
            crf_state::INSIDE
        }
        _ => return None,
    };

    let mut masks = vec![mature_mask; len];
    apply_sorting_prefix(&mut masks, sorting, mature_mask, len.saturating_sub(1));
    if !verify_label_mask_satisfiable(&masks) {
        return None;
    }
    Some(CrfMaskBuildResult {
        label_masks: masks,
        has_oriented_topo_dom: false,
        n_term_sorting_marginalized: false,
        adjacent_tm_junctions_relaxed: 0,
    })
}

fn apply_sorting_prefix(
    masks: &mut [u16],
    sorting: SortingPrefixSpec,
    post_mask: u16,
    max_cleave_exclusive: usize,
) {
    let limit = max_cleave_exclusive.min(masks.len().saturating_sub(1));
    if limit == 0 {
        return;
    }
    if let Some(exact_end) = sorting.exact_end_1based {
        let end0 = usize::from(exact_end).min(limit);
        for slot in &mut masks[..end0] {
            *slot = sorting.state_bit;
        }
    } else {
        // Uncertain cleavage (`1..?`): guarantee N-terminal core, marginalize cleavage window.
        let (min_len, max_len) = match sorting.state_bit {
            crf_state::CTP => (15usize, 140usize),
            crf_state::MTP => (10usize, 120usize),
            _ => (10usize, 70usize),
        };
        let core_end = min_len.min(limit);
        let flex_end = max_len.min(limit);
        for slot in &mut masks[..core_end] {
            *slot = sorting.state_bit;
        }
        for slot in &mut masks[core_end..flex_end] {
            *slot = sorting.state_bit | post_mask;
        }
    }
}

fn build_membrane_masks(spec: &CrfMaskBuildSpec<'_>, is_beta: bool) -> Option<CrfMaskBuildResult> {
    let len = spec.seq_len;
    let min_d = usize::from(spec.min_tm_duration_aa.max(1));
    if min_d > 32 {
        return None;
    }
    if !is_beta && len < min_d {
        return None;
    }
    let loop_mask = if is_beta {
        crf_state::OMP_LOOP_MASK
    } else {
        crf_state::ALPHA_LOOP_MASK
    };
    let tm_mask = if is_beta {
        crf_state::BETA_OMP_MASK
    } else {
        crf_state::ALPHA_TM_MASK
    };
    let wildcard_mask = if is_beta {
        crf_state::OMP_WILDCARD_MASK
    } else {
        crf_state::ALPHA_WILDCARD_MASK
    };

    // 1. Initialize baseline mask: loop on observed positions, wildcard on unobserved slab positions.
    let mut masks = vec![loop_mask; len];
    if let Some(obs) = spec.slab_observed {
        for (i, slot) in masks.iter_mut().enumerate() {
            if !obs.get(i).copied().unwrap_or(false) {
                *slot = wildcard_mask;
            }
        }
    }

    // 2. Apply non-rule `TOPO_DOM` compartment annotations (strictly inside loop regions).
    let (loop_side_mask, has_oriented) =
        apply_topo_dom_annotations(&mut masks, spec.topo_doms, is_beta);

    // 3. Apply confirmed TM/OMP spans (directed if flanked by consistent `TOPO_DOM`, else partial-label).
    let cleaned_spans = sanitize_tm_spans(spec.tm_spans, len);
    if cleaned_spans.is_empty() {
        return None;
    }
    for sp in &cleaned_spans {
        let s0 = usize::from(sp.start_1based - 1);
        let e0 = usize::from(sp.end_1based);
        let directed = infer_directed_tm_bit(s0, e0, &loop_side_mask, is_beta);
        let span_mask = directed.unwrap_or(tm_mask);
        for slot in &mut masks[s0..e0] {
            *slot = span_mask;
        }
    }

    // 4. Apply verified N-terminal sorting prefix (if present).
    apply_membrane_verified_sorting(
        &mut masks,
        spec,
        &cleaned_spans,
        &loop_side_mask,
        loop_mask,
        is_beta,
    );

    // 5. Apply `INTRAMEM` re-entrant loops (only on alpha-TM chains).
    if !is_beta {
        apply_intramem_masks(&mut masks, spec.intramems, &loop_side_mask, len);
    }

    // 5b. Apply `SilverSlab3d` non-TM partial wildcarding (strictly on `SilverSlab3d`, never `Gold269`/`SilverNonRule`).
    apply_silver_slab_non_tm_wildcard(
        &mut masks,
        &cleaned_spans,
        spec,
        loop_mask,
        wildcard_mask,
        is_beta,
    );

    // 6. Anti-SP-Poisoning N-terminal marginalization (`INV-TOPO-CRF-SATISFIABLE-1`).
    let n_term_sorting_marginalized =
        apply_anti_sp_poisoning_marginalization(&mut masks, spec, &cleaned_spans, is_beta);

    // 7. Relax 0-gap adjacent TM junctions (`end_k + 1 == start_{k+1}`).
    let adjacent_tm_junctions_relaxed =
        relax_adjacent_tm_junctions(&mut masks, &cleaned_spans, loop_mask, tm_mask);

    // 7b. Relax `< D` aa or junction-shortened `AlphaTM` spans for semi-Markov duration `D >= 2`.
    if !is_beta && min_d > 1 {
        let _ = relax_alpha_tm_masks_for_min_duration(&mut masks, min_d);
    }

    // 8. Verify CRF path satisfiability; if `TOPO_DOM` conflicts, relax oriented labels to partial-label.
    if verify_label_mask_satisfiable_with_min_tm_duration(&masks, min_d) {
        return Some(CrfMaskBuildResult {
            label_masks: masks,
            has_oriented_topo_dom: has_oriented,
            n_term_sorting_marginalized,
            adjacent_tm_junctions_relaxed,
        });
    }

    // Graceful conflict relaxation: relax oriented loops & directed TMs to subgraph partial-label.
    let mut relaxed_spec = spec.clone();
    relaxed_spec.topo_doms = &[];
    let mut fallback = build_unoriented_membrane_masks(&relaxed_spec, &cleaned_spans, is_beta);
    if !verify_label_mask_satisfiable_with_min_tm_duration(&fallback.label_masks, min_d) {
        return None;
    }
    fallback.n_term_sorting_marginalized =
        fallback.n_term_sorting_marginalized || n_term_sorting_marginalized;
    Some(fallback)
}

fn apply_topo_dom_annotations(
    masks: &mut [u16],
    topo_doms: &[ParsedTopoDomFt],
    is_beta: bool,
) -> (Vec<u16>, bool) {
    let len = masks.len();
    let mut loop_side_mask = vec![0u16; len];
    for dom in topo_doms {
        let bit = map_topo_dom_bit(dom.side, is_beta);
        let s0 = usize::from(dom.start_1based.saturating_sub(1)).min(len);
        let e0 = usize::from(dom.end_1based).min(len);
        for slot in &mut loop_side_mask[s0..e0] {
            *slot |= bit;
        }
    }
    let mut has_oriented = false;
    for (slot, &side_bit) in masks.iter_mut().zip(loop_side_mask.iter()) {
        if side_bit.is_power_of_two() {
            *slot = side_bit;
            has_oriented = true;
        }
    }
    (loop_side_mask, has_oriented)
}

fn apply_membrane_verified_sorting(
    masks: &mut [u16],
    spec: &CrfMaskBuildSpec<'_>,
    cleaned_spans: &[Span1Based],
    loop_side_mask: &[u16],
    loop_mask: u16,
    is_beta: bool,
) {
    let Some(sorting) = spec.verified_sorting else {
        return;
    };
    let len = masks.len();
    let first_tm_s0 = usize::from(cleaned_spans[0].start_1based - 1);
    let post_mask = match (sorting.state_bit, is_beta) {
        (crf_state::SEC_SPI, true) => crf_state::OMP_PERIPLASM,
        (crf_state::SEC_SPI | crf_state::SEC_SPII | crf_state::TAT, false) => crf_state::OUTSIDE,
        _ => loop_mask,
    };
    let cleave_cap = if first_tm_s0 > 0 {
        first_tm_s0
    } else {
        len.saturating_sub(1)
    };
    apply_sorting_prefix(masks, sorting, post_mask, cleave_cap);
    if let Some(exact_end) = sorting.exact_end_1based {
        let end0 = usize::from(exact_end).min(first_tm_s0);
        if sorting.state_bit == crf_state::SEC_SPI && end0 < first_tm_s0 {
            let known_side = if is_beta {
                crf_state::OMP_PERIPLASM
            } else {
                crf_state::OUTSIDE
            };
            for (i, slot) in masks[end0..first_tm_s0].iter_mut().enumerate() {
                let abs_i = end0 + i;
                let is_obs = spec
                    .slab_observed
                    .is_none_or(|o| o.get(abs_i).copied().unwrap_or(false));
                if is_obs && loop_side_mask[abs_i] == 0 {
                    *slot = known_side;
                }
            }
        }
    }
}

fn build_unoriented_membrane_masks(
    spec: &CrfMaskBuildSpec<'_>,
    cleaned_spans: &[Span1Based],
    is_beta: bool,
) -> CrfMaskBuildResult {
    let len = spec.seq_len;
    let loop_mask = if is_beta {
        crf_state::OMP_LOOP_MASK
    } else {
        crf_state::ALPHA_LOOP_MASK
    };
    let tm_mask = if is_beta {
        crf_state::BETA_OMP_MASK
    } else {
        crf_state::ALPHA_TM_MASK
    };
    let wildcard_mask = if is_beta {
        crf_state::OMP_WILDCARD_MASK
    } else {
        crf_state::ALPHA_WILDCARD_MASK
    };

    let mut masks = vec![loop_mask; len];
    if let Some(obs) = spec.slab_observed {
        for (i, slot) in masks.iter_mut().enumerate() {
            if !obs.get(i).copied().unwrap_or(false) {
                *slot = wildcard_mask;
            }
        }
    }
    for sp in cleaned_spans {
        let s0 = usize::from(sp.start_1based - 1);
        let e0 = usize::from(sp.end_1based);
        for slot in &mut masks[s0..e0] {
            *slot = tm_mask;
        }
    }
    let first_tm_s0 = usize::from(cleaned_spans[0].start_1based - 1);
    if let Some(sorting) = spec.verified_sorting {
        let cleave_cap = if first_tm_s0 > 0 {
            first_tm_s0
        } else {
            len.saturating_sub(1)
        };
        apply_sorting_prefix(&mut masks, sorting, loop_mask, cleave_cap);
    }
    if !is_beta {
        for im in spec.intramems {
            let s0 = usize::from(im.start_1based.saturating_sub(1)).min(len);
            let e0 = usize::from(im.end_1based).min(len);
            for slot in &mut masks[s0..e0] {
                *slot |= crf_state::ALPHA_WILDCARD_MASK;
            }
        }
    }
    apply_silver_slab_non_tm_wildcard(
        &mut masks,
        cleaned_spans,
        spec,
        loop_mask,
        wildcard_mask,
        is_beta,
    );
    let n_term_sorting_marginalized =
        apply_anti_sp_poisoning_marginalization(&mut masks, spec, cleaned_spans, is_beta);
    let adjacent_tm_junctions_relaxed =
        relax_adjacent_tm_junctions(&mut masks, cleaned_spans, loop_mask, tm_mask);
    let min_d = usize::from(spec.min_tm_duration_aa.max(1));
    if !is_beta && min_d > 1 {
        let _ = relax_alpha_tm_masks_for_min_duration(&mut masks, min_d);
    }
    CrfMaskBuildResult {
        label_masks: masks,
        has_oriented_topo_dom: false,
        n_term_sorting_marginalized,
        adjacent_tm_junctions_relaxed,
    }
}

fn apply_silver_slab_non_tm_wildcard(
    masks: &mut [u16],
    cleaned_spans: &[Span1Based],
    spec: &CrfMaskBuildSpec<'_>,
    loop_mask: u16,
    wildcard_mask: u16,
    is_beta: bool,
) {
    if cleaned_spans.is_empty() {
        return;
    }
    match spec.silver_slab_non_tm_policy {
        SilverSlabNonTmPolicy::StrictLoop => {}
        SilverSlabNonTmPolicy::PartialWildcard {
            min_boundary_dist_aa,
        } => {
            if spec.slab_observed.is_none() {
                return;
            }
            let len = masks.len();
            let collar = usize::from(min_boundary_dist_aa.saturating_sub(1));
            let (domain_start, domain_end) = if is_beta {
                let first_s = usize::from(cleaned_spans[0].start_1based - 1);
                let last_e =
                    usize::from(cleaned_spans[cleaned_spans.len() - 1].end_1based).min(len);
                (first_s, last_e)
            } else {
                (0, len)
            };
            if domain_start >= domain_end {
                return;
            }
            let mut near_span = vec![false; len];
            for sp in cleaned_spans {
                let s0 = usize::from(sp.start_1based - 1);
                let e0 = usize::from(sp.end_1based).min(len);
                let lo = s0.saturating_sub(collar);
                let hi = e0.saturating_add(collar).min(len);
                for slot in &mut near_span[lo..hi] {
                    *slot = true;
                }
            }
            for i in domain_start..domain_end {
                if !near_span[i] && masks[i] == loop_mask {
                    masks[i] = wildcard_mask;
                }
            }
        }
        SilverSlabNonTmPolicy::HeadgroupCollar { collar_aa } => {
            apply_memprotmd_headgroup_collar(
                masks,
                cleaned_spans,
                spec,
                loop_mask,
                is_beta,
                collar_aa,
            );
        }
    }
}

fn apply_memprotmd_headgroup_collar(
    masks: &mut [u16],
    cleaned_spans: &[Span1Based],
    spec: &CrfMaskBuildSpec<'_>,
    loop_mask: u16,
    is_beta: bool,
    collar_aa: u8,
) {
    let collar = usize::from(collar_aa);
    let len = masks.len();
    if collar == 0 || len == 0 {
        return;
    }
    let tm_mask = if is_beta {
        crf_state::BETA_OMP_MASK
    } else {
        crf_state::ALPHA_TM_MASK
    };
    let sorting_bits =
        crf_state::SEC_SPI | crf_state::SEC_SPII | crf_state::TAT | crf_state::MTP | crf_state::CTP;

    let mut is_core = vec![false; len];
    for sp in cleaned_spans {
        let s0 = usize::from(sp.start_1based - 1);
        let e0 = usize::from(sp.end_1based).min(len);
        for slot in &mut is_core[s0..e0] {
            *slot = true;
        }
    }
    let mut is_protected_loop = vec![false; len];
    for &p1 in spec.protected_loop_positions_1based {
        if p1 >= 1 {
            let p0 = usize::from(p1 - 1);
            if p0 < len {
                is_protected_loop[p0] = true;
            }
        }
    }

    let can_widen = |i: usize, m: u16| -> bool {
        if is_core[i] || is_protected_loop[i] {
            return false;
        }
        if let Some(obs) = spec.slab_observed
            && !obs.get(i).copied().unwrap_or(false)
        {
            return false;
        }
        (m & loop_mask) != 0 && (m & sorting_bits) == 0
    };

    for (idx, sp) in cleaned_spans.iter().enumerate() {
        let s0 = usize::from(sp.start_1based - 1);
        let e0 = usize::from(sp.end_1based).min(len);
        if s0 >= e0 {
            continue;
        }
        let span_tm = masks[s0] & tm_mask;
        if span_tm == 0 {
            continue;
        }
        // Symmetrically cap inter-TM collar walks so every observed inter-TM loop of length
        // `gap >= 1` retains at least 1 strict-loop midpoint separator residue, preventing two
        // consecutive alternating spans from collapsing into a single merged TM segment.
        let n_cap = if idx > 0 {
            let prev_e0 = usize::from(cleaned_spans[idx - 1].end_1based).min(len);
            let gap = s0.saturating_sub(prev_e0);
            collar.min(gap.saturating_sub(1) / 2)
        } else {
            collar
        };
        let c_cap = if idx + 1 < cleaned_spans.len() {
            let next_s0 = usize::from(cleaned_spans[idx + 1].start_1based - 1);
            let gap = next_s0.saturating_sub(e0);
            collar.min(gap.saturating_sub(1) / 2)
        } else {
            collar
        };
        // Walk outward N-terminally up to `n_cap` residues; stop at core/NAG/sorting/unobserved.
        for step in 1..=n_cap {
            let Some(i) = s0.checked_sub(step) else {
                break;
            };
            if !can_widen(i, masks[i]) {
                break;
            }
            masks[i] |= span_tm;
        }
        // Walk outward C-terminally up to `c_cap` residues; stop at core/NAG/sorting/unobserved.
        for step in 0..c_cap {
            let i = e0 + step;
            if i >= len || !can_widen(i, masks[i]) {
                break;
            }
            masks[i] |= span_tm;
        }
    }
}

/// Deterministic multi-step duration-satisfiability relaxation for `AlphaTM` masks under
/// semi-Markov minimum duration `min_d >= 2` (handles `< D`-aa spans, boundary-clipped spans,
/// and 0-gap `D + D` junctions).
pub fn relax_alpha_tm_masks_for_min_duration(masks: &mut [u16], min_d: usize) -> bool {
    if verify_label_mask_satisfiable_with_min_tm_duration(masks, min_d) {
        return true;
    }
    let len = masks.len();
    if len < min_d {
        return false;
    }

    // Collect strict AlphaTM runs (positions requiring AlphaTM and forbidding loops).
    let is_strict_tm =
        |m: u16| (m & crf_state::ALPHA_TM_MASK) != 0 && (m & crf_state::ALPHA_LOOP_MASK) == 0;
    let is_junction =
        |m: u16| (m & crf_state::ALPHA_TM_MASK) != 0 && (m & crf_state::ALPHA_LOOP_MASK) != 0;

    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < len {
        if is_strict_tm(masks[i]) {
            let s = i;
            while i < len && is_strict_tm(masks[i]) {
                i += 1;
            }
            runs.push((s, i));
        } else {
            i += 1;
        }
    }

    // Pass 1: expand collars asymmetrically around any short or junction-adjacent strict TM run.
    for &(s, e) in &runs {
        let run_len = e - s;
        let touches_j = (s > 0 && is_junction(masks[s - 1])) || (e < len && is_junction(masks[e]));
        let needed = if touches_j { min_d + 1 } else { min_d };
        if run_len >= needed {
            continue;
        }
        let deficit = needed - run_len;
        let left_avail = s;
        let right_avail = len - e;
        let left_want = deficit / 2;
        let mut left_take = left_want.min(left_avail);
        let right_take = (deficit - left_take).min(right_avail);
        if left_take + right_take < deficit {
            left_take = (deficit - right_take).min(left_avail);
        }
        for slot in &mut masks[s - left_take..s] {
            *slot |= crf_state::ALPHA_WILDCARD_MASK;
        }
        for slot in &mut masks[e..e + right_take] {
            *slot |= crf_state::ALPHA_WILDCARD_MASK;
        }
    }
    if verify_label_mask_satisfiable_with_min_tm_duration(masks, min_d) {
        return true;
    }

    // Pass 2: if still unsatisfiable (e.g., tightly packed short spans), widen the short runs themselves.
    for &(s, e) in &runs {
        let run_len = e - s;
        let touches_j = (s > 0 && is_junction(masks[s - 1])) || (e < len && is_junction(masks[e]));
        if run_len < min_d || (touches_j && run_len <= min_d + 1) {
            for slot in &mut masks[s..e] {
                *slot |= crf_state::ALPHA_WILDCARD_MASK;
            }
        }
    }
    verify_label_mask_satisfiable_with_min_tm_duration(masks, min_d)
}

fn map_topo_dom_bit(side: TopoDomSide, is_beta: bool) -> u16 {
    if is_beta {
        match side {
            TopoDomSide::Periplasmic | TopoDomSide::Inside => crf_state::OMP_PERIPLASM,
            TopoDomSide::Outside => crf_state::OMP_OUTSIDE,
        }
    } else {
        match side {
            TopoDomSide::Inside => crf_state::INSIDE,
            TopoDomSide::Outside | TopoDomSide::Periplasmic => crf_state::OUTSIDE,
        }
    }
}

fn sanitize_tm_spans(spans: &[Span1Based], seq_len: usize) -> Vec<Span1Based> {
    let mut clipped: Vec<Span1Based> = spans
        .iter()
        .filter_map(|sp| {
            if sp.start_1based == 0 || sp.end_1based < sp.start_1based {
                return None;
            }
            let s = usize::from(sp.start_1based).min(seq_len);
            let e = usize::from(sp.end_1based).min(seq_len);
            if s == 0 || e < s {
                return None;
            }
            Some(Span1Based {
                start_1based: u16::try_from(s).ok()?,
                end_1based: u16::try_from(e).ok()?,
            })
        })
        .collect();
    clipped.sort_by_key(|sp| (sp.start_1based, sp.end_1based));
    // Merge strictly overlapping spans (preserving 0-gap adjacent spans as distinct helices/strands).
    let mut merged: Vec<Span1Based> = Vec::with_capacity(clipped.len());
    for sp in clipped {
        if let Some(last) = merged.last_mut()
            && sp.start_1based <= last.end_1based
        {
            last.end_1based = last.end_1based.max(sp.end_1based);
            continue;
        }
        merged.push(sp);
    }
    merged
}

fn infer_directed_tm_bit(
    s0: usize,
    e0: usize,
    loop_side_mask: &[u16],
    is_beta: bool,
) -> Option<u16> {
    let before = s0
        .checked_sub(1)
        .and_then(|idx| loop_side_mask.get(idx).copied())
        .filter(|&m| m.is_power_of_two());
    let after = loop_side_mask
        .get(e0)
        .copied()
        .filter(|&m| m.is_power_of_two());
    if is_beta {
        match (before, after) {
            (Some(crf_state::OMP_PERIPLASM), Some(crf_state::OMP_OUTSIDE)) => {
                Some(crf_state::BETA_OMP_IN_TO_OUT)
            }
            (Some(crf_state::OMP_OUTSIDE), Some(crf_state::OMP_PERIPLASM)) => {
                Some(crf_state::BETA_OMP_OUT_TO_IN)
            }
            _ => None,
        }
    } else {
        match (before, after) {
            (Some(crf_state::INSIDE), Some(crf_state::OUTSIDE)) => {
                Some(crf_state::ALPHA_TM_IN_TO_OUT)
            }
            (Some(crf_state::OUTSIDE), Some(crf_state::INSIDE)) => {
                Some(crf_state::ALPHA_TM_OUT_TO_IN)
            }
            _ => None,
        }
    }
}

fn apply_intramem_masks(
    masks: &mut [u16],
    intramems: &[ParsedIntramemFt],
    loop_side_mask: &[u16],
    len: usize,
) {
    for im in intramems {
        let s0 = usize::from(im.start_1based.saturating_sub(1)).min(len);
        let e0 = usize::from(im.end_1based).min(len);
        if s0 >= e0 {
            continue;
        }
        let before = s0
            .checked_sub(1)
            .and_then(|idx| loop_side_mask.get(idx).copied())
            .filter(|&m| m.is_power_of_two());
        let after = loop_side_mask
            .get(e0)
            .copied()
            .filter(|&m| m.is_power_of_two());
        let im_mask = match (before, after) {
            (Some(b), Some(a)) if b == a => b,
            _ => crf_state::ALPHA_WILDCARD_MASK,
        };
        for slot in &mut masks[s0..e0] {
            *slot = im_mask;
        }
    }
}

fn apply_anti_sp_poisoning_marginalization(
    masks: &mut [u16],
    spec: &CrfMaskBuildSpec<'_>,
    cleaned_spans: &[Span1Based],
    is_beta: bool,
) -> bool {
    if spec.verified_sorting.is_some() {
        return false;
    }
    let has_topo_at_1 = spec.topo_doms.iter().any(|d| d.start_1based == 1);
    if has_topo_at_1 {
        return false;
    }

    let first_tm_s0 = usize::from(cleaned_spans[0].start_1based - 1);
    let first_topo_s0 = spec
        .topo_doms
        .iter()
        .map(|d| usize::from(d.start_1based.saturating_sub(1)))
        .min()
        .unwrap_or(spec.seq_len);
    let bio_window = if is_beta || spec.coarse_tax.is_prokaryote() {
        70usize
    } else {
        140usize
    };
    let hard_cap = first_tm_s0
        .min(first_topo_s0)
        .min(bio_window)
        .min(spec.seq_len.saturating_sub(1));
    if hard_cap == 0 {
        return false;
    }

    // Determine residue-0-anchored unobserved prefix length on `SilverSlab3d`.
    let unobs_prefix_len = spec.slab_observed.map_or(0, |obs| {
        obs.iter().take(hard_cap).take_while(|&&v| !v).count()
    });
    let marg_end = if spec.has_rule_only_sorting {
        hard_cap
    } else {
        unobs_prefix_len
    };
    if marg_end == 0 {
        return false;
    }

    let sort_bits = compatible_sorting_states(spec.primary_class, spec.coarse_tax);
    if sort_bits == 0 {
        return false;
    }
    for slot in &mut masks[..marg_end] {
        *slot |= sort_bits;
    }
    true
}

fn relax_adjacent_tm_junctions(
    masks: &mut [u16],
    cleaned_spans: &[Span1Based],
    loop_mask: u16,
    tm_mask: u16,
) -> usize {
    let mut relaxed = 0usize;
    let junction_mask = loop_mask | tm_mask;
    for pair in cleaned_spans.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if a.end_1based.saturating_add(1) == b.start_1based {
            let left_idx = usize::from(a.end_1based - 1);
            let right_idx = usize::from(b.start_1based - 1);
            if let Some(slot) = masks.get_mut(left_idx) {
                *slot |= junction_mask;
            }
            if let Some(slot) = masks.get_mut(right_idx) {
                *slot |= junction_mask;
            }
            relaxed += 1;
        }
    }
    relaxed
}
