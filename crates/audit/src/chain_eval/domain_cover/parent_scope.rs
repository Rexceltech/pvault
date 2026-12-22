//! Explicit-Parent Mutation Partitioning, Initiator-Met1 Exemption & Mature Scored-Span
//! Fitness Scope Resolution (`pvault_audit::chain_eval::domain_cover::parent_scope`).

use super::intervals::ChainDomainArchitecture;
use super::{MIN_DOMAIN_SCOPED_SPAN_AA, MIN_UNCOVERED_DOMAIN_SEGMENT_LEN};
use crate::chain_eval::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
use crate::structural_model::DomainResidueMap;
use pvault_core::epistasis::{ConstructFitnessSummary, FitnessScope};
use pvault_core::types::{
    CentroidCol, CentroidCol0, Construct, ConstructPos1, ConstructSpan1, FrameProjection, Residue,
};

/// Minimum scored mature-cargo query coverage (`75.0%`; Hopf et al. 2017) required for
/// whole-construct mutational ΔE fitness scoring (`INV-W1C-2`).
const MIN_PARENT_FITNESS_COVERAGE_PCT: f32 = 75.0;
/// Minimum scored mature-cargo coverage (`50.0%`) for unannotated domain-scoped mutational ΔE
/// scoring (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_CARGO_COV_PCT: f32 = 50.0;
/// Minimum scored mature-cargo coverage (`40.0%`) when an annotated `.pdom` globular domain
/// (`>= GLOCAL_MIN_DOMAIN_LEN`) achieves `>= 75.0%` within-domain aligned coverage
/// (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_ANNOTATED_CARGO_COV_PCT: f32 = 40.0;
/// Minimum within-domain coverage (`75.0%`) for an annotated globular `.pdom` domain to unlock
/// the `40.0%..50.0%` domain-scoped fitness pathway (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_WITHIN_DOMAIN_COV_PCT: usize = 75;
/// Maximum number of sorted, deduplicated 1-based out-of-domain mutation positions surfaced on
/// `ConstructFitnessSummary.unscored_out_of_domain_positions` (`INV-PR4-FITNESS-SCOPE-1`).
const MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS: usize = 32;

#[inline]
pub(super) fn round_pct_1dp(pct: f32) -> f32 {
    (pct * 10.0).round() / 10.0
}

#[inline]
fn round_domain_scoped_cov_pct(pct: f32) -> f32 {
    round_pct_1dp(pct.clamp(0.1, 100.0))
}

#[inline]
pub(in crate::chain_eval) fn aligned_coverage_pct(aligned_cols: usize, mature_len: usize) -> f32 {
    if mature_len == 0 {
        0.0
    } else {
        let clamped = aligned_cols.min(mature_len);
        ((clamped as f32) * 100.0 / (mature_len as f32)).clamp(0.0, 100.0)
    }
}

/// Counts aligned mature columns and computes their 1-based inclusive expressed/eval-frame
/// envelope strictly inside `mature_bounds` (`scored_span ⊆ mature_span`, `INV-PR4-FITNESS-SCOPE-1`),
/// splitting across any internal `>= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN` (`45 aa`) unaligned gap so
/// short aligned micro-islands cannot stretch `scored_span` across an emitted
/// `UNAUDITED_UNALIGNED_SEGMENT` (`INV-W9-SPAN-DISJOINT-8`, fixing `ADH1B P00325`).
pub(super) fn compute_mature_scored_span_and_count_with_map(
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    residue_map: &DomainResidueMap,
    mature_bounds: (usize, usize),
) -> (usize, Option<ConstructSpan1>) {
    let Some(cols) = win_cols_opt else {
        return (0, None);
    };
    let (mat_s0, mat_e0) = mature_bounds;
    let mut aligned_pos: Vec<usize> = Vec::new();
    for (rel_i, opt_col) in cols.iter().enumerate() {
        let Some(full_i) = residue_map.local_to_construct0(rel_i) else {
            continue;
        };
        if opt_col.is_some() && full_i >= mat_s0 && full_i < mat_e0 {
            aligned_pos.push(full_i);
        }
    }
    if aligned_pos.is_empty() {
        return (0, None);
    }
    aligned_pos.sort_unstable();
    aligned_pos.dedup();
    // Split aligned columns across any internal unaligned gap of length
    // `>= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN` (`45 aa`) and bound `scored_span` strictly to the
    // primary aligned block so `scored_span ∩ UNAUDITED_UNALIGNED_SEGMENT == ∅` unconditionally.
    let mut best_block = (0usize, 0usize, 0usize); // (count, first_pos, last_pos)
    let mut cur_start = aligned_pos[0];
    let mut cur_end = aligned_pos[0];
    let mut cur_count = 1usize;
    for &p in &aligned_pos[1..] {
        let gap = p.saturating_sub(cur_end).saturating_sub(1);
        if gap >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
            if cur_count > best_block.0 {
                best_block = (cur_count, cur_start, cur_end);
            }
            cur_start = p;
            cur_end = p;
            cur_count = 1;
        } else {
            cur_end = p;
            cur_count += 1;
        }
    }
    if cur_count > best_block.0 {
        best_block = (cur_count, cur_start, cur_end);
    }
    let (count, lo, hi) = best_block;
    let span = ConstructSpan1::from_raw_1based(
        u16::try_from(lo.saturating_add(1)).unwrap_or(u16::MAX),
        u16::try_from(hi.saturating_add(1)).unwrap_or(u16::MAX),
    );
    (count, span)
}

/// Counts aligned mature columns and computes their 1-based inclusive expressed/eval-frame
/// envelope strictly inside `mature_bounds` for a contiguous window starting at `win_s0`
/// (`scored_span ⊆ mature_span`, `INV-PR4-FITNESS-SCOPE-1`).
#[cfg(test)]
pub(crate) fn compute_mature_scored_span_and_count(
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    win_s0: usize,
    mature_bounds: (usize, usize),
) -> (usize, Option<ConstructSpan1>) {
    let Some(cols) = win_cols_opt else {
        return (0, None);
    };
    let map = DomainResidueMap::contiguous(win_s0, win_s0.saturating_add(cols.len()));
    compute_mature_scored_span_and_count_with_map(Some(cols), &map, mature_bounds)
}

/// Evaluates Gotoh match columns for one `< MIN_UNCOVERED_DOMAIN_SEGMENT_LEN`-bridged interval
/// `[rel_lo..=rel_hi]` inside `mature_bounds`, borrowing `chain_residues` zero-copy when the
/// mapped interval is contiguous.
fn count_bridged_interval_gotoh_cols(
    residue_map: &DomainResidueMap,
    chain_residues: &[Residue],
    centroid_residues: &[Residue],
    rel_lo: usize,
    rel_hi: usize,
    interval_some_count: usize,
) -> usize {
    let interval_len = rel_hi.saturating_sub(rel_lo).saturating_add(1);
    if interval_some_count >= interval_len || interval_len == 0 {
        return interval_some_count.min(interval_len);
    }
    let borrowed = residue_map
        .local_to_construct0(rel_lo)
        .zip(residue_map.local_to_construct0(rel_hi))
        .and_then(|(full_lo, full_hi)| {
            (full_hi.saturating_sub(full_lo).saturating_add(1) == interval_len)
                .then(|| chain_residues.get(full_lo..=full_hi))
                .flatten()
        });
    let owned: Vec<Residue>;
    let slice: &[Residue] = if let Some(s) = borrowed {
        s
    } else {
        owned = (rel_lo..=rel_hi)
            .filter_map(|ri| {
                residue_map
                    .local_to_construct0(ri)
                    .and_then(|fi| chain_residues.get(fi).copied())
            })
            .collect();
        &owned
    };
    if slice.is_empty() {
        return interval_some_count;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(slice, centroid_residues);
    let mapped = (0..slice.len())
        .filter(|&i| proj.project_raw_0based(i).is_some())
        .count();
    interval_some_count.max(mapped.min(slice.len()))
}

/// Resolves mature aligned column count and 1-based inclusive scored span inside `mature_bounds`,
/// rescuing interior Swiss-cheese `< 45 aa` `None` holes in `aligned_query_cols` on divergent
/// clusters (`UniRef30` `30%–50%` centroid identity) via per-interval Gotoh projection against
/// `centroid_residues` (`INV-6`, `#9e`).
///
/// Short-circuits in $O(L)$ with zero Gotoh DP whenever `aligned_query_cols` is empty, dense
/// (`span_len <= anchor_count`), already satisfies `WholeCargo` coverage (`>= 75%` and
/// `< MIN_UNCOVERED_DOMAIN_SEGMENT_LEN` uncovered), or narrower than `MIN_DOMAIN_SCOPED_SPAN_AA`.
/// Never bridges across terminal overhangs outside `anchor_span` or interior `>= 45 aa` unaligned
/// domain inserts.
pub(crate) fn resolve_mature_scored_span_and_count_with_centroid(
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    residue_map: &DomainResidueMap,
    chain_residues: &[Residue],
    centroid_residues: &[Residue],
    mature_bounds: (usize, usize),
    denominator_len: usize,
) -> (usize, Option<ConstructSpan1>) {
    let (anchor_count, anchor_span) =
        compute_mature_scored_span_and_count_with_map(win_cols_opt, residue_map, mature_bounds);
    let (Some(cols), Some(span)) = (win_cols_opt, anchor_span) else {
        return (anchor_count, anchor_span);
    };
    let eff_denom = denominator_len.max(mature_bounds.1.saturating_sub(mature_bounds.0));
    let span_len = usize::from(span.len_u16());
    if anchor_count == 0
        || centroid_residues.is_empty()
        || (anchor_count.saturating_mul(100) >= eff_denom.saturating_mul(75)
            && eff_denom.saturating_sub(anchor_count) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN)
        || span_len <= anchor_count
        || span_len < MIN_DOMAIN_SCOPED_SPAN_AA
    {
        return (anchor_count, anchor_span);
    }

    let (mat_s0, mat_e0) = mature_bounds;
    let mut rescued_total = 0usize;
    let mut cur_interval: Option<(usize, usize, usize, usize)> = None;
    // Tuple: `(rel_lo, rel_hi, last_full, some_count)`
    for (rel_i, opt_col) in cols.iter().enumerate() {
        if opt_col.is_none() {
            continue;
        }
        let Some(full_i) = residue_map.local_to_construct0(rel_i) else {
            continue;
        };
        if full_i < mat_s0 || full_i >= mat_e0 {
            continue;
        }
        match cur_interval {
            None => {
                cur_interval = Some((rel_i, rel_i, full_i, 1));
            }
            Some((rel_lo, rel_hi, last_full, some_cnt)) => {
                let construct_gap = full_i.saturating_sub(last_full).saturating_sub(1);
                let local_gap = rel_i.saturating_sub(rel_hi).saturating_sub(1);
                if construct_gap < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
                    && local_gap < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
                {
                    cur_interval = Some((rel_lo, rel_i, full_i, some_cnt + 1));
                } else {
                    rescued_total =
                        rescued_total.saturating_add(count_bridged_interval_gotoh_cols(
                            residue_map,
                            chain_residues,
                            centroid_residues,
                            rel_lo,
                            rel_hi,
                            some_cnt,
                        ));
                    cur_interval = Some((rel_i, rel_i, full_i, 1));
                }
            }
        }
    }
    if let Some((rel_lo, rel_hi, _, some_cnt)) = cur_interval {
        rescued_total = rescued_total.saturating_add(count_bridged_interval_gotoh_cols(
            residue_map,
            chain_residues,
            centroid_residues,
            rel_lo,
            rel_hi,
            some_cnt,
        ));
    }
    (anchor_count.max(rescued_total), anchor_span)
}

pub(crate) struct FitnessScopeCandidate<'a> {
    pub(crate) aligned_cov_pct: f32,
    pub(crate) mature_aligned_cols: usize,
    pub(crate) scored_span: Option<ConstructSpan1>,
    pub(crate) unaudited_segments: &'a [ConstructSpan1],
    pub(crate) has_well_covered_annotated_domain: bool,
    pub(crate) excluded_globular_domain: bool,
    pub(crate) has_sub_glocal_fitness_window: bool,
}

/// Unified explicit-parent [`FitnessScope`] resolver shared across single-chain MSA, multi-domain
/// MSA, and standalone `Mpnn3dOnly` scoring (`INV-PR3-PARENT-EXACT-DIFF-5` Contract A).
///
/// Leaves [`resolve_fitness_scope`] (`INV-PR4-FITNESS-SCOPE-1`) completely unchanged for
/// unanchored/centroid audits while guaranteeing consistent `WholeCargo` vs. `DomainScoped` vs.
/// `None` (`AbstainedLowCoverage`) transitions for all `explicit_parent` audits.
pub(in crate::chain_eval) fn resolve_explicit_parent_fitness_scope(
    mature_len: usize,
    parent_scored_cols: usize,
    scored_span: Option<ConstructSpan1>,
) -> Option<FitnessScope> {
    if mature_len == 0 || parent_scored_cols < MIN_DOMAIN_SCOPED_SPAN_AA {
        return None;
    }
    let cov_pct = aligned_coverage_pct(parent_scored_cols, mature_len);
    if !cov_pct.is_finite() {
        return None;
    }
    let outside_mature = mature_len.saturating_sub(parent_scored_cols);
    if cov_pct >= MIN_PARENT_FITNESS_COVERAGE_PCT
        && outside_mature < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
    {
        return Some(FitnessScope::WholeCargo);
    }
    let span = scored_span?;
    if usize::from(span.len_u16()) < MIN_DOMAIN_SCOPED_SPAN_AA {
        return None;
    }
    let rounded_cov = round_domain_scoped_cov_pct(cov_pct);
    Some(FitnessScope::DomainScoped {
        scored_span: span,
        cargo_coverage_pct: rounded_cov,
    })
}

/// Minimum aligned overlap (`30 aa`) and aligned-span identity (`50.0%`) required before an
/// explicit `parent` sequence activates parent-anchored fitness or conservation evaluation
/// (`INV-PR3-PARENT-EXACT-DIFF-5`).
const MIN_EXPLICIT_PARENT_ALIGNED_COLS: usize = 30;
const MIN_EXPLICIT_PARENT_ALIGNED_PCT_ID: f32 = 50.0;
/// Terminal padding (`<= 25 aa`) retained around `query`'s aligned span on `parent` when passing
/// `explicit_parent_residues` into `viewport.rs`, matching `classify_column_defect`'s `< 25 aa`
/// terminal deletion window while preventing `50–268 MiB` polyprotein Gotoh trace allocations.
const EXPLICIT_PARENT_VIEWPORT_PAD_AA: usize = 25;

/// Closed 1-byte classification of whether a construct's expressed N-terminal `Met1`
/// (`construct_pos0 == 0`) is a synthetic cloning initiator prepended onto an N-terminally
/// truncated internal domain (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum InitiatorMet1Exemption {
    #[default]
    None = 0,
    ExemptLeadingMet1 = 1,
}

const _: () = assert!(core::mem::size_of::<InitiatorMet1Exemption>() == 1);
const _: () = assert!(core::mem::size_of::<Option<InitiatorMet1Exemption>>() == 1);

impl InitiatorMet1Exemption {
    #[inline]
    pub(in crate::chain_eval) const fn is_exempt(self) -> bool {
        matches!(self, Self::ExemptLeadingMet1)
    }
}

/// Minimum contiguous post-`Met1` local domain window (`5..=10 aa`) and exact WT identity (`>= 80%`)
/// required to classify leading `query[0] == Met` at `construct_pos0 == 0` as a synthetic cloning
/// initiator rather than a real N-terminal mutation or mismatch cluster
/// (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
const SYNTHETIC_M1_MIN_BODY_WINDOW_AA: usize = 5;
const SYNTHETIC_M1_MAX_BODY_WINDOW_AA: usize = 10;

/// Detects whether `query_slice[0] == Residue::M` at expressed construct position `0` is a
/// synthetic cloning initiator `Met1` aligned to an internal non-Met reference residue
/// `ref_pos0 > 0` immediately preceding a contiguous `>= 80%`-identical WT domain body
/// (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
fn detect_synthetic_initiator_m1_from_projection(
    query_slice: &[Residue],
    ref_slice: &[Residue],
    proj: &FrameProjection<Construct, Construct>,
    starts_at_expressed_pos0: bool,
) -> InitiatorMet1Exemption {
    if !starts_at_expressed_pos0
        || query_slice.len() <= SYNTHETIC_M1_MIN_BODY_WINDOW_AA
        || query_slice[0] != Residue::M
    {
        return InitiatorMet1Exemption::None;
    }
    let (ref_pos0, body_ref_start0) = match proj
        .project_raw_0based(0)
        .map(pvault_core::types::Pos0::as_usize)
    {
        // Case A (e.g., p53 L93M where BLOSUM62(M, L) > 0): M1 aligns directly onto internal `ref_pos0 > 0`.
        Some(r0) if r0 > 0 => (r0, r0.saturating_add(1)),
        // Case B (e.g., EGFR E711M where BLOSUM62(M, E) < 0): local SW clips M1 (`None`) and anchors
        // `query[1]` onto internal `body_ref_start0 >= 2` (so replaced `ref_pos0 = b0 - 1 >= 1 > 0`).
        None => {
            let Some(b0) = proj
                .project_raw_0based(1)
                .map(pvault_core::types::Pos0::as_usize)
            else {
                return InitiatorMet1Exemption::None;
            };
            if b0 < 2 {
                return InitiatorMet1Exemption::None;
            }
            (b0 - 1, b0)
        }
        Some(_) => return InitiatorMet1Exemption::None,
    };
    if ref_slice.get(ref_pos0).copied() == Some(Residue::M) {
        return InitiatorMet1Exemption::None;
    }
    let window_len = (query_slice.len() - 1).min(SYNTHETIC_M1_MAX_BODY_WINDOW_AA);
    if body_ref_start0.saturating_add(window_len) > ref_slice.len() {
        return InitiatorMet1Exemption::None;
    }
    let mut exact = 0usize;
    for k in 0..window_len {
        let expected_ref = body_ref_start0 + k;
        if proj
            .project_raw_0based(1 + k)
            .map(pvault_core::types::Pos0::as_usize)
            == Some(expected_ref)
            && query_slice[1 + k] == ref_slice[expected_ref]
        {
            exact += 1;
        }
    }
    if exact.saturating_mul(5) >= window_len.saturating_mul(4) {
        InitiatorMet1Exemption::ExemptLeadingMet1
    } else {
        InitiatorMet1Exemption::None
    }
}

/// Convenience wrapper building a `FrameProjection` only when all cheap leading-`Met1`
/// preconditions pass (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
pub(crate) fn detect_synthetic_initiator_m1_vs_ref(
    query_slice: &[Residue],
    ref_slice: &[Residue],
    starts_at_expressed_pos0: bool,
) -> InitiatorMet1Exemption {
    if !starts_at_expressed_pos0
        || query_slice.len() <= SYNTHETIC_M1_MIN_BODY_WINDOW_AA
        || ref_slice.len() <= SYNTHETIC_M1_MIN_BODY_WINDOW_AA
        || query_slice[0] != Residue::M
    {
        return InitiatorMet1Exemption::None;
    }
    let proj = FrameProjection::<Construct, Construct>::build(query_slice, ref_slice);
    detect_synthetic_initiator_m1_from_projection(query_slice, ref_slice, &proj, true)
}

/// Drops local index `0` from `residue_map`, shifting the leading segment's start by `+1` so
/// `&window_res[1..]` projects onto exact original 1-based construct coordinates while preserving
/// the unshifted `boundary_anchor` (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
pub(in crate::chain_eval) fn drop_leading_residue_from_map(
    residue_map: &DomainResidueMap,
    seq_len: usize,
) -> DomainResidueMap {
    let mut shifted_segs = Vec::with_capacity(residue_map.segments().len());
    let mut skipped_first = false;
    for seg in residue_map.segments() {
        if skipped_first {
            shifted_segs.push((seg.construct_start0, seg.construct_end0()));
        } else {
            skipped_first = true;
            if seg.len > 1 {
                shifted_segs.push((seg.construct_start0.saturating_add(1), seg.construct_end0()));
            }
        }
    }
    DomainResidueMap::from_segments_0based(&shifted_segs, seq_len)
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct AlignedExplicitParentSlice {
    pub(crate) q_lo: usize,
    pub(crate) q_hi: usize,
    pub(crate) p_lo: usize,
    pub(crate) p_hi: usize,
    pub(in crate::chain_eval) padded_p_lo: usize,
    pub(in crate::chain_eval) padded_p_hi: usize,
    pub(in crate::chain_eval) initiator_m1_exemption: InitiatorMet1Exemption,
}

#[cfg(test)]
impl AlignedExplicitParentSlice {
    pub(crate) const fn for_test(q_lo: usize, q_hi: usize, p_lo: usize, p_hi: usize) -> Self {
        Self {
            q_lo,
            q_hi,
            p_lo,
            p_hi,
            padded_p_lo: p_lo,
            padded_p_hi: p_hi,
            initiator_m1_exemption: InitiatorMet1Exemption::None,
        }
    }
}

pub(in crate::chain_eval) fn align_query_slice_to_explicit_parent_with_proj(
    query_slice: &[Residue],
    parent_res: &[Residue],
    min_query_cov_pct: Option<usize>,
    starts_at_expressed_pos0: bool,
) -> Option<(
    AlignedExplicitParentSlice,
    FrameProjection<Construct, Construct>,
)> {
    if query_slice.is_empty() || parent_res.is_empty() {
        return None;
    }
    let proj = FrameProjection::<Construct, Construct>::build(query_slice, parent_res);
    let initiator_m1_exemption = detect_synthetic_initiator_m1_from_projection(
        query_slice,
        parent_res,
        &proj,
        starts_at_expressed_pos0,
    );
    let mut aligned_cols = 0usize;
    let mut exact_matches = 0usize;
    let mut first_q = None;
    let mut last_q = 0usize;
    let mut first_p = None;
    let mut last_p = 0usize;
    let start_qi = usize::from(initiator_m1_exemption.is_exempt());
    for (qi, &q_aa) in query_slice.iter().enumerate().skip(start_qi) {
        if let Some(p0) = proj.project_raw_0based(qi) {
            let pi = p0.as_usize();
            if let Some(&p_aa) = parent_res.get(pi) {
                aligned_cols += 1;
                if q_aa == p_aa {
                    exact_matches += 1;
                }
                first_q.get_or_insert(qi);
                last_q = qi;
                first_p.get_or_insert(pi);
                last_p = pi;
            }
        }
    }
    let (Some(q_lo), Some(p_lo)) = (first_q, first_p) else {
        return None;
    };
    if aligned_cols < MIN_EXPLICIT_PARENT_ALIGNED_COLS {
        return None;
    }
    let aligned_pct_id = (exact_matches as f32) * 100.0 / (aligned_cols as f32);
    if aligned_pct_id < MIN_EXPLICIT_PARENT_ALIGNED_PCT_ID {
        return None;
    }
    let effective_query_len = query_slice.len().saturating_sub(start_qi).max(1);
    if let Some(min_cov) = min_query_cov_pct
        && aligned_cols.saturating_mul(100) < effective_query_len.saturating_mul(min_cov)
    {
        return None;
    }
    let padded_p_lo = p_lo.saturating_sub(EXPLICIT_PARENT_VIEWPORT_PAD_AA);
    let padded_p_hi = last_p
        .saturating_add(EXPLICIT_PARENT_VIEWPORT_PAD_AA)
        .min(parent_res.len() - 1);
    Some((
        AlignedExplicitParentSlice {
            q_lo,
            q_hi: last_q,
            p_lo,
            p_hi: last_p,
            padded_p_lo,
            padded_p_hi,
            initiator_m1_exemption,
        },
        proj,
    ))
}

#[inline]
pub(crate) fn align_query_slice_to_explicit_parent(
    query_slice: &[Residue],
    parent_res: &[Residue],
    min_query_cov_pct: Option<usize>,
    starts_at_expressed_pos0: bool,
) -> Option<AlignedExplicitParentSlice> {
    align_query_slice_to_explicit_parent_with_proj(
        query_slice,
        parent_res,
        min_query_cov_pct,
        starts_at_expressed_pos0,
    )
    .map(|(aln, _)| aln)
}

pub(super) fn resolve_fitness_scope_or_abstain(
    cand: &FitnessScopeCandidate<'_>,
    reference: &ReferenceAnchor,
) -> Result<FitnessScope, FitnessEvalOutcome> {
    resolve_fitness_scope(cand).ok_or_else(|| FitnessEvalOutcome::AbstainedLowCoverage {
        aligned_cov_pct: cand.aligned_cov_pct,
        reference: reference.clone(),
    })
}

/// Resolves the closed 4-surface [`FitnessScope`] governing whether mutational ΔE scoring runs as
/// `WholeCargo`, `DomainScoped`, or abstains (`None` -> `AbstainedLowCoverage`)
/// (`INV-PR4-FITNESS-SCOPE-1`).
pub(crate) fn resolve_fitness_scope(cand: &FitnessScopeCandidate<'_>) -> Option<FitnessScope> {
    if !cand.aligned_cov_pct.is_finite() {
        return None;
    }
    if cand.aligned_cov_pct >= MIN_PARENT_FITNESS_COVERAGE_PCT {
        return Some(FitnessScope::WholeCargo);
    }
    let scored_span = cand.scored_span?;
    if cand.mature_aligned_cols < MIN_DOMAIN_SCOPED_SPAN_AA
        || usize::from(scored_span.len_u16()) < MIN_DOMAIN_SCOPED_SPAN_AA
        || !cand.unaudited_segments.is_empty()
        || cand.excluded_globular_domain
        || cand.has_sub_glocal_fitness_window
    {
        return None;
    }
    let passes_cov_gate = cand.aligned_cov_pct >= MIN_DOMAIN_SCOPED_CARGO_COV_PCT
        || (cand.aligned_cov_pct >= MIN_DOMAIN_SCOPED_ANNOTATED_CARGO_COV_PCT
            && cand.has_well_covered_annotated_domain);
    if !passes_cov_gate {
        return None;
    }
    let rounded_cov = round_domain_scoped_cov_pct(cand.aligned_cov_pct);
    Some(FitnessScope::DomainScoped {
        scored_span,
        cargo_coverage_pct: rounded_cov,
    })
}

pub(super) fn has_well_covered_annotated_domain<C: AsRef<[Option<CentroidCol0>]>>(
    arch: &ChainDomainArchitecture<'_>,
    mature_bounds: Option<(usize, usize)>,
    fitness_windows: &[(DomainResidueMap, C)],
) -> bool {
    let Some((mat_s0, mat_e0)) = mature_bounds else {
        return false;
    };
    if fitness_windows.is_empty() {
        return false;
    }
    arch.annotated_globular_pdom_spans()
        .any(|(dom_s0, dom_e0)| {
            let eff_s0 = dom_s0.max(mat_s0);
            let eff_e0 = dom_e0.min(mat_e0);
            let eff_len = eff_e0.saturating_sub(eff_s0);
            if eff_len < MIN_DOMAIN_SCOPED_SPAN_AA {
                return false;
            }
            let aligned_in_dom: usize = fitness_windows
                .iter()
                .map(|(residue_map, cols)| {
                    compute_mature_scored_span_and_count_with_map(
                        Some(cols.as_ref()),
                        residue_map,
                        (eff_s0, eff_e0),
                    )
                    .0
                })
                .sum();
            aligned_in_dom.min(eff_len).saturating_mul(100)
                >= eff_len.saturating_mul(MIN_DOMAIN_SCOPED_WITHIN_DOMAIN_COV_PCT)
        })
}

/// Single-pass partition of query-vs-parent mutations (substitutions and internal indels)
/// relative to an actual aligned `scored_span` (`INV-1`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ParentDomainMutationPartition {
    pub(crate) unscored_positions: Vec<ConstructPos1>,
    pub(in crate::chain_eval) in_domain_mutations: u16,
    pub(in crate::chain_eval) total_unscored_mutations: u16,
}

/// Closed outcome of unifying parent-domain mutation coverage across Mode-1 (`domain_cover.rs`)
/// and Mode-2 (`mpnn.rs`) (`INV-1`).
#[derive(Clone, Debug)]
enum ParentDomainMutationScope {
    Scored {
        effective_scope: FitnessScope,
        unscored_positions: Vec<ConstructPos1>,
        min_total_mutated_positions: u16,
    },
    AllMutationsOutsideScoredDomain {
        unscored_positions: Vec<ConstructPos1>,
    },
}

/// Cohesive inputs for [`finalize_parent_domain_mutation_scope`].
pub(in crate::chain_eval) struct ParentDomainScopeInput<'a> {
    pub(in crate::chain_eval) mature_residues: &'a [Residue],
    pub(in crate::chain_eval) mature_start_offset0: usize,
    pub(in crate::chain_eval) parent_residues: &'a [Residue],
    pub(in crate::chain_eval) fitness_scope: FitnessScope,
    pub(in crate::chain_eval) actual_scored_span: Option<ConstructSpan1>,
    pub(in crate::chain_eval) scored_cols: usize,
    pub(in crate::chain_eval) m1_exempt: InitiatorMet1Exemption,
    pub(in crate::chain_eval) summary_mutated_positions: u16,
    pub(in crate::chain_eval) summary_delta_e_total: f32,
}

fn push_unscored_pos(out: &mut Vec<ConstructPos1>, pos1: ConstructPos1) {
    if out.len() < MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS {
        out.push(pos1);
    }
}

pub(crate) fn partition_parent_mutations_by_scored_span(
    mature_res: &[Residue],
    mat_s0: usize,
    parent_residues: &[Residue],
    scored_span: ConstructSpan1,
    m1_exempt: InitiatorMet1Exemption,
) -> ParentDomainMutationPartition {
    if mature_res.is_empty() || parent_residues.is_empty() || mature_res == parent_residues {
        return ParentDomainMutationPartition::default();
    }
    let sc_start = scored_span.start_1based();
    let sc_end = scored_span.end_1based();
    let proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        mature_res,
        parent_residues,
    );
    let mut unscored_positions = Vec::new();
    let mut in_domain_mutations = 0u16;
    let mut total_unscored_mutations = 0u16;

    if mature_res.len() == parent_residues.len() && proj.is_one_to_one() {
        for (m_idx, (&q_aa, &p_aa)) in mature_res.iter().zip(parent_residues.iter()).enumerate() {
            if q_aa == p_aa || !q_aa.is_canonical() || !p_aa.is_canonical() {
                continue;
            }
            let Some(pos1) =
                ConstructPos1::try_from_usize(mat_s0.saturating_add(m_idx).saturating_add(1))
            else {
                continue;
            };
            if m1_exempt.is_exempt() && pos1.get() == 1 {
                continue;
            }
            if pos1.get() >= sc_start && pos1.get() <= sc_end {
                in_domain_mutations = in_domain_mutations.saturating_add(1);
            } else {
                total_unscored_mutations = total_unscored_mutations.saturating_add(1);
                push_unscored_pos(&mut unscored_positions, pos1);
            }
        }
    } else {
        let mut prev_mapped: Option<(u16, usize)> = None;
        for (m_idx, &q_aa) in mature_res.iter().enumerate() {
            let Some(pos1) =
                ConstructPos1::try_from_usize(mat_s0.saturating_add(m_idx).saturating_add(1))
            else {
                continue;
            };
            if m1_exempt.is_exempt() && pos1.get() == 1 {
                continue;
            }
            let pos_raw = pos1.get();
            let Some(p_idx) = proj
                .project_raw_0based(m_idx)
                .map(pvault_core::types::Pos0::as_usize)
            else {
                if pos_raw >= sc_start && pos_raw <= sc_end {
                    in_domain_mutations = in_domain_mutations.saturating_add(1);
                }
                continue;
            };
            if let Some((prev_pos_raw, prev_p)) = prev_mapped
                && p_idx > prev_p + 1
                && prev_pos_raw <= sc_end
                && pos_raw >= sc_start
            {
                let del_len = u16::try_from(p_idx - prev_p - 1).unwrap_or(u16::MAX);
                in_domain_mutations = in_domain_mutations.saturating_add(del_len);
            }
            prev_mapped = Some((pos_raw, p_idx));
            let Some(&p_aa) = parent_residues.get(p_idx) else {
                continue;
            };
            if q_aa == p_aa || !q_aa.is_canonical() || !p_aa.is_canonical() {
                continue;
            }
            if pos_raw >= sc_start && pos_raw <= sc_end {
                in_domain_mutations = in_domain_mutations.saturating_add(1);
            } else {
                total_unscored_mutations = total_unscored_mutations.saturating_add(1);
                push_unscored_pos(&mut unscored_positions, pos1);
            }
        }
    }
    unscored_positions.sort_unstable();
    unscored_positions.dedup();
    ParentDomainMutationPartition {
        unscored_positions,
        in_domain_mutations,
        total_unscored_mutations,
    }
}

/// Canonical unified Mode-1 / Mode-2 parent-anchored mutation finalizer (`INV-1`).
///
/// Evaluates query-vs-parent mutations against the actual aligned `scored_span` across both
/// `WholeCargo` and `DomainScoped` candidate scopes, abstaining cleanly when 100% of parent
/// mutations fall outside `scored_span` and harmonizing `FitnessScope` + `mutated_positions`
/// when both in-domain and out-of-domain mutations coexist (satisfying Rules 23 and 35).
fn finalize_parent_domain_mutation_scope(
    inp: &ParentDomainScopeInput<'_>,
) -> ParentDomainMutationScope {
    let span_opt = match inp.fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => Some(scored_span),
        FitnessScope::WholeCargo => inp.actual_scored_span,
    };
    let Some(scored_span) = span_opt else {
        return ParentDomainMutationScope::Scored {
            effective_scope: inp.fitness_scope,
            unscored_positions: Vec::new(),
            min_total_mutated_positions: inp.summary_mutated_positions,
        };
    };
    let part = partition_parent_mutations_by_scored_span(
        inp.mature_residues,
        inp.mature_start_offset0,
        inp.parent_residues,
        scored_span,
        inp.m1_exempt,
    );
    if part.unscored_positions.is_empty() {
        return ParentDomainMutationScope::Scored {
            effective_scope: inp.fitness_scope,
            unscored_positions: Vec::new(),
            min_total_mutated_positions: inp.summary_mutated_positions,
        };
    }
    let has_in_domain_signal = part.in_domain_mutations > 0
        || (inp.summary_delta_e_total.is_finite() && inp.summary_delta_e_total.abs() > 1e-5);
    if !has_in_domain_signal {
        return ParentDomainMutationScope::AllMutationsOutsideScoredDomain {
            unscored_positions: part.unscored_positions,
        };
    }
    let effective_scope = match inp.fitness_scope {
        FitnessScope::DomainScoped { .. } => inp.fitness_scope,
        FitnessScope::WholeCargo => {
            let cov = round_domain_scoped_cov_pct(aligned_coverage_pct(
                inp.scored_cols,
                inp.mature_residues.len(),
            ));
            FitnessScope::DomainScoped {
                scored_span,
                cargo_coverage_pct: cov,
            }
        }
    };
    let unscored_floor = u16::try_from(part.unscored_positions.len())
        .unwrap_or(u16::MAX)
        .saturating_add(1);
    let min_total_mutated_positions = inp
        .summary_mutated_positions
        .max(
            part.in_domain_mutations
                .saturating_add(part.total_unscored_mutations),
        )
        .max(unscored_floor);
    ParentDomainMutationScope::Scored {
        effective_scope,
        unscored_positions: part.unscored_positions,
        min_total_mutated_positions,
    }
}

pub(in crate::chain_eval) fn apply_parent_domain_scope_to_summary(
    summary: &mut ConstructFitnessSummary,
    inp: &ParentDomainScopeInput<'_>,
    anchor: &ReferenceAnchor,
) -> Result<FitnessScope, FitnessEvalOutcome> {
    match finalize_parent_domain_mutation_scope(inp) {
        ParentDomainMutationScope::AllMutationsOutsideScoredDomain { unscored_positions } => {
            Err(FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain {
                unscored_positions,
                reference: anchor.clone(),
            })
        }
        ParentDomainMutationScope::Scored {
            effective_scope,
            unscored_positions,
            min_total_mutated_positions,
        } => {
            summary.fitness_scope = Some(effective_scope);
            summary.unscored_out_of_domain_positions = unscored_positions;
            summary.mutated_positions = summary.mutated_positions.max(min_total_mutated_positions);
            Ok(effective_scope)
        }
    }
}

/// Cohesive guard flags governing `DomainScoped` admission in multi-domain cover evaluations
/// (`INV-PR4-FITNESS-SCOPE-1`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct DomainScopedFitnessGuards {
    pub(crate) has_well_covered_annotated_domain: bool,
    pub(crate) excluded_globular_domain: bool,
    pub(crate) has_sub_glocal_fitness_window: bool,
}
