//! 1-based construct topology span ADTs, Harbury coiled-coil oligomerization / stutter trackers,
//! and peer-reviewed `SEG20` (Wootton & Federhen 1993) / `TOP-IDP25` (Campen et al. 2008) IDR span scanners.

use super::super::coiled_coil_hmm::{
    COILED_COIL_MIN_SPAN_LEN, visit_coiled_coil_segments_residues,
};
use super::super::{KYTE_DOOLITTLE_TENTHS_32, Residue};
use super::topology::{
    SEG_IDR_WINDOW, SEG20_ENTROPY_DELTA_Q10, SEG20_LOG2_N, SEG20_LOW_COMPLEXITY_THRESHOLD_Q10,
    SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON, SEG20_MIN_CANONICAL_RESIDUES, hessa_segment_dg_kcal,
    visit_hessa_tm_spans_residues,
};
use super::topology_luts::{HESSA_TM_MAX_LEN, HESSA_TM_MIN_LEN};
use crate::types::ConstructSpan1;
use serde::{Deserialize, Serialize};

/// Closed 4-variant classification for 1-based closed `[start_pos, end_pos]` construct topology spans
/// (`size_of::<Option<TopologySpanKind>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopologySpanKind {
    TransmembraneHelix = 1,
    SignalPeptide = 2,
    CoiledCoil = 3,
    LowComplexityIdr = 4,
}

const _: () = assert!(core::mem::size_of::<TopologySpanKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopologySpanKind>>() == 1);

/// Closed 3-variant Harbury (1993) / Woolfson `LOGICOIL` oligomerization state classification
/// for coiled-coil heptad repeats (`size_of::<Option<CoiledCoilOligomerState>>() == 1`,
/// `INV-CC-HARBURY-OLIGOMER-STUTTER-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CoiledCoilOligomerState {
    ParallelDimer = 1,
    Trimer = 2,
    Tetramer = 3,
}

const _: () = assert!(core::mem::size_of::<CoiledCoilOligomerState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CoiledCoilOligomerState>>() == 1);

impl CoiledCoilOligomerState {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParallelDimer => "parallel_dimer",
            Self::Trimer => "trimer",
            Self::Tetramer => "tetramer",
        }
    }
}

/// Maximum un-excluded, non-structured residue micro-gap bridged when coalescing contiguous
/// intrinsic-disorder regions (`Kabsch & Sander 1983` DSSP `>= 4 aa` minimum secondary-structure
/// element floor; shared single source of truth across Rust and TypeScript).
pub const IDR_UNION_GAP_BRIDGE_RESIDUES: u16 = 3;

/// Closed 3-variant provenance classification for `TopologySpanKind::LowComplexityIdr` spans
/// (`size_of::<Option<DisorderSpanProvenance>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`,
/// `INV-TRUST-DISORDER-PROV-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DisorderSpanProvenance {
    /// Verified disordered by 3D evidence (AFDB `pLDDT < 50` + zero LR contacts, or experimental
    /// PDB proportional `PV3DGAP1` internal missing density / `SEQRES` terminal overhang / extreme B-factor loop).
    #[serde(rename = "confirmed_3d")]
    Confirmed3d = 1,
    /// Derived solely from 1D `TOP-IDP25` / `SEG-20` sequence predictors (`INFO`-only fallback).
    #[serde(rename = "fallback_1d")]
    Fallback1d = 2,
    /// Moderate-confidence or mixed 3D-covered region (`>= 90%` template coverage) carrying a
    /// 1D disorder signal below the `>= 50 aa` pure `pLDDT < 50` 3D-confirmed threshold
    /// (`INV-TRUST-DISORDER-PROV-2`).
    #[serde(rename = "moderate_3d_with_1d_signal")]
    Moderate3dWith1dSignal = 3,
}

const _: () = assert!(core::mem::size_of::<DisorderSpanProvenance>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisorderSpanProvenance>>() == 1);

impl DisorderSpanProvenance {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Confirmed3d => "confirmed_3d",
            Self::Fallback1d => "fallback_1d",
            Self::Moderate3dWith1dSignal => "moderate_3d_with_1d_signal",
        }
    }
}

/// 1-based closed residue interval `span` (`ConstructSpan1`) merged across adjacent or overlapping
/// windows of the same [`TopologySpanKind`] (and same [`DisorderSpanProvenance`] for IDRs).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopologySpanDto {
    pub kind: TopologySpanKind,
    pub span: ConstructSpan1,
    pub peak_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<DisorderSpanProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oligomer_state: Option<CoiledCoilOligomerState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heptad_stutters: Option<u8>,
}

/// Cohesive 1-based closed `[start_pos, end_pos]` residue interval (`4 bytes`, `Copy`),
/// avoiding unnamed `(u16, u16)` coordinate pairs across IDR exclusions and crop windows.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ResidueSpan1Based {
    pub(super) start_pos: u16,
    pub(super) end_pos: u16,
}

impl ResidueSpan1Based {
    #[inline]
    pub(super) const fn new(start_pos: u16, end_pos: u16) -> Self {
        Self { start_pos, end_pos }
    }

    #[inline]
    pub(super) const fn from_span1(span: ConstructSpan1) -> Self {
        Self {
            start_pos: span.start_1based(),
            end_pos: span.end_1based(),
        }
    }

    #[inline]
    pub(super) const fn to_span1(self) -> Option<ConstructSpan1> {
        ConstructSpan1::from_raw_1based(self.start_pos, self.end_pos)
    }

    #[inline]
    pub(super) const fn len(self) -> u16 {
        if self.end_pos >= self.start_pos {
            self.end_pos
                .saturating_sub(self.start_pos)
                .saturating_add(1)
        } else {
            0
        }
    }

    #[inline]
    pub(super) const fn overlaps(self, other: Self) -> bool {
        self.start_pos <= other.end_pos && self.end_pos >= other.start_pos
    }
}

/// Shared scan context for mature-chain intrinsic disorder (`SEG20` and `TOP-IDP25`)
/// sliding-window evaluators (`seq_len_u16` bounded at the type level to `<= u16::MAX`).
pub(super) struct MatureChainIdrScanCtx<'a> {
    pub(super) residues: &'a [Residue],
    pub(super) mature_start: usize,
    pub(super) seq_len_u16: u16,
    pub(super) metal_exclusions: &'a [ResidueSpan1Based],
}

/// Direction for combining `peak_score` when coalescing adjacent topology windows of the same unit.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SpanPeakAggregation {
    /// Higher values indicate stronger signal (e.g., `TOP-IDP25` propensity, Lupas coiled-coil score).
    Maximize,
    /// Lower values indicate stronger signal (e.g., `SEG-20` Shannon entropy in bits).
    Minimize,
}

/// Physical unit provenance for `TopologySpanKind::LowComplexityIdr` `peak_score` during
/// span coalescing (`INV-SEG20-UNIT-AND-X-PURITY-5`), preventing cross-unit numeric comparisons.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IdrScoreUnit {
    Seg20EntropyBits,
    TopIdp25Propensity,
}

/// Typed 1D intrinsic-disorder window score preserving exact physical units.
#[derive(Copy, Clone, Debug)]
enum IdrWindowScore {
    Seg20MinEntropyBits(f32),
    TopIdp25MaxPropensity(f32),
}

impl IdrWindowScore {
    #[inline]
    const fn unit(self) -> IdrScoreUnit {
        match self {
            Self::Seg20MinEntropyBits(_) => IdrScoreUnit::Seg20EntropyBits,
            Self::TopIdp25MaxPropensity(_) => IdrScoreUnit::TopIdp25Propensity,
        }
    }

    #[inline]
    const fn value(self) -> f32 {
        match self {
            Self::Seg20MinEntropyBits(v) | Self::TopIdp25MaxPropensity(v) => v,
        }
    }
}

fn push_or_merge_topology_span_with_gap(
    spans: &mut Vec<TopologySpanDto>,
    kind: TopologySpanKind,
    window: ResidueSpan1Based,
    score: f32,
    max_gap: u16,
    agg: SpanPeakAggregation,
) {
    if let Some(last) = spans.iter_mut().rev().find(|s| s.kind == kind)
        && window.start_pos
            <= last
                .span
                .end_1based()
                .saturating_add(max_gap.saturating_add(1))
    {
        if let Some(merged) = ConstructSpan1::from_raw_1based(
            last.span.start_1based().min(window.start_pos),
            last.span.end_1based().max(window.end_pos),
        ) {
            last.span = merged;
        }
        let replace = match agg {
            SpanPeakAggregation::Maximize => score > last.peak_score,
            SpanPeakAggregation::Minimize => score < last.peak_score,
        };
        if replace {
            last.peak_score = score;
        }
        return;
    }
    if let Some(span) = window.to_span1() {
        spans.push(TopologySpanDto {
            kind,
            span,
            peak_score: score,
            provenance: (kind == TopologySpanKind::LowComplexityIdr)
                .then_some(DisorderSpanProvenance::Fallback1d),
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "seq_len_u16: u16 bounds 1-based TM span coordinates <= u16::MAX, and dg_mcal in [-20_000, +2_000] is exact in IEEE-754 f32"
)]
pub(super) fn append_tm_topology_spans(
    residues: &[Residue],
    mature_start: usize,
    seq_len_u16: u16,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(seq_len_u16).min(residues.len());
    if mature_start >= seq_len {
        return;
    }
    let mature = &residues[mature_start..seq_len];
    visit_hessa_tm_spans_residues(mature, |tm| {
        let start_1 = (mature_start + tm.start_0based + 1) as u16;
        let end_1 = (mature_start + tm.start_0based + tm.len) as u16;
        if let Some(span) = ConstructSpan1::from_raw_1based(start_1, end_1) {
            // Store insertion stability (-DeltaG_app in kcal/mol, rounded to 0.01) so higher
            // peak_score universally indicates stronger membrane insertion across primary_tm_span.
            let stability_kcal = (((-tm.dg_mcal) as f32) / 1000.0 * 100.0).round() / 100.0;
            spans.push(TopologySpanDto {
                kind: TopologySpanKind::TransmembraneHelix,
                span,
                peak_score: stability_kcal,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            });
        }
    });
}

/// Finds the minimum Hessa et al. (2007) $\Delta G_{\text{app}}$ (`kcal/mol`) `19..=23`-aa
/// window within `[allowed_start_1based..=allowed_end_1based]` that overlaps the candidate 1-based
/// interval `[cand_start_1based..=cand_end_1based]` by at least `min_overlap_aa` residues.
///
/// Returns `(best_span, best_dg_kcal)` breaking ties deterministically by earliest start then
/// shortest length, without altering `Section 6` `count_tm_helices_19` parity.
#[must_use]
pub fn best_hessa_window_dg_kcal_overlapping(
    residues: &[Residue],
    cand_span: ConstructSpan1,
    allowed_bounds: ConstructSpan1,
    min_overlap_aa: usize,
) -> Option<(ConstructSpan1, f32)> {
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len < HESSA_TM_MIN_LEN {
        return None;
    }
    let allow_s0 = usize::from(allowed_bounds.start_1based().saturating_sub(1)).min(seq_len);
    let allow_e0 = usize::from(allowed_bounds.end_1based()).min(seq_len);
    if allow_e0.saturating_sub(allow_s0) < HESSA_TM_MIN_LEN {
        return None;
    }
    let cand_s0 = usize::from(cand_span.start_1based().saturating_sub(1)).min(seq_len);
    let cand_e0 = usize::from(cand_span.end_1based()).min(seq_len);
    let req_ov = min_overlap_aa.max(1);
    let scan_s0 = cand_s0
        .saturating_sub(HESSA_TM_MAX_LEN.saturating_sub(req_ov))
        .max(allow_s0);
    let scan_max_s0 = cand_e0
        .saturating_sub(req_ov)
        .min(allow_e0.saturating_sub(HESSA_TM_MIN_LEN));
    if scan_s0 > scan_max_s0 {
        return None;
    }
    let mut best: Option<(ConstructSpan1, f32)> = None;
    for s0 in scan_s0..=scan_max_s0 {
        let max_len = HESSA_TM_MAX_LEN.min(allow_e0 - s0);
        for len in HESSA_TM_MIN_LEN..=max_len {
            let e0 = s0 + len;
            let ov_lo = s0.max(cand_s0);
            let ov_hi = e0.min(cand_e0);
            if ov_hi.saturating_sub(ov_lo) < req_ov {
                continue;
            }
            let Some(dg_kcal) = hessa_segment_dg_kcal(&residues[s0..e0]) else {
                continue;
            };
            let (Ok(s1), Ok(e1)) = (u16::try_from(s0 + 1), u16::try_from(e0)) else {
                continue;
            };
            let Some(span) = ConstructSpan1::from_raw_1based(s1, e1) else {
                continue;
            };
            let is_better =
                best.is_none_or(|(best_sp, best_dg)| match dg_kcal.total_cmp(&best_dg) {
                    core::cmp::Ordering::Less => true,
                    core::cmp::Ordering::Equal => {
                        (span.start_1based(), span.len_u16())
                            < (best_sp.start_1based(), best_sp.len_u16())
                    }
                    core::cmp::Ordering::Greater => false,
                });
            if is_better {
                best = Some((span, dg_kcal));
            }
        }
    }
    best
}

pub(super) fn append_coiled_coil_topology_spans(
    residues: &[Residue],
    seq_len_u16: u16,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(seq_len_u16).min(residues.len());
    let mature_start = spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide)
        .map_or(0usize, |s| usize::from(s.span.end_1based()).min(seq_len));
    if seq_len.saturating_sub(mature_start) < COILED_COIL_MIN_SPAN_LEN {
        return;
    }
    visit_coiled_coil_segments_residues(&residues[mature_start..seq_len], |seg| {
        let Some(start_1) = u16::try_from(mature_start + seg.start_0based + 1).ok() else {
            return;
        };
        let Some(end_1) = u16::try_from((mature_start + seg.end_0based_excl).min(seq_len)).ok()
        else {
            return;
        };
        if let Some(span) = ConstructSpan1::from_raw_1based(start_1, end_1.min(seq_len_u16)) {
            let peak_score = (seg.peak_posterior * 100.0).round() / 100.0;
            spans.push(TopologySpanDto {
                kind: TopologySpanKind::CoiledCoil,
                span,
                peak_score,
                provenance: None,
                oligomer_state: seg.oligomer_state,
                heptad_stutters: Some(seg.heptad_stutters),
            });
        }
    });
}

/// Exact **Campen et al. (2008) *Protein Pept. Lett.* 15(9):956–963 Table 2 `TOP-IDP`**
/// amino acid intrinsic-disorder propensity scale in fixed-point milli-units (`× 1000`, `64 B`
/// single cache line) indexed by `Residue::as_u8() & 0x1F` (`INV-IDR-PROPENSITY-SEPARATION-1`).
///
/// Order-promoting residues (`< 0`, 7 residues): `W = -0.884`, `F = -0.697`, `Y = -0.510`,
/// `I = -0.486`, `M = -0.397`, `L = -0.326`, `V = -0.121`.
/// Disorder-promoting residues (`> 0`, 13 residues): `N = +0.007`, `C = +0.020`, `T = +0.059`,
/// `A = +0.060`, `G = +0.166`, `R = +0.180`, `D = +0.192`, `H = +0.303`, `Q = +0.318`,
/// `S = +0.341`, `K = +0.586`, `E = +0.736`, `P = +0.987`. Non-canonical codes (`20..32`) = `0`.
pub const TOP_IDP_MILLI_WEIGHTS_32: [i16; 32] = [
    60,   // 0: A (+0.060)
    20,   // 1: C (+0.020)
    192,  // 2: D (+0.192)
    736,  // 3: E (+0.736)
    -697, // 4: F (-0.697)
    166,  // 5: G (+0.166)
    303,  // 6: H (+0.303)
    -486, // 7: I (-0.486)
    586,  // 8: K (+0.586)
    -326, // 9: L (-0.326)
    -397, // 10: M (-0.397)
    7,    // 11: N (+0.007)
    987,  // 12: P (+0.987)
    318,  // 13: Q (+0.318)
    180,  // 14: R (+0.180)
    341,  // 15: S (+0.341)
    59,   // 16: T (+0.059)
    -121, // 17: V (-0.121)
    -884, // 18: W (-0.884)
    -510, // 19: Y (-0.510)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Bitmask of the 7 negative (`< 0`) order-promoting hydrophobic/aromatic residues in
/// Campen et al. (2008) Table 2 (`F, I, L, M, V, W, Y`).
const ORDER_PROMOTING_AA_MASK: u32 =
    (1 << 4) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 18) | (1 << 19);

const IDR_PROPENSITY_WINDOW: usize = 25;
/// 25-residue milli-unit sum threshold (`>= 5_000` => mean Campen `TOP-IDP >= +0.200`, strictly
/// above the Swiss-Prot globular proteome mean `+0.082`).
const IDR_PROPENSITY_THRESHOLD_MILLI: i32 = 5_000;
const TOP_IDP_WINDOW_MILLI_DENOM: f32 = 25_000.0;
const _: () = assert!(IDR_PROPENSITY_WINDOW * 1_000 == 25_000);
const IDR_MAX_ORDER_RESIDUES: i32 = 5;
const IDR_GAP_BRIDGE_RESIDUES: u16 = 5;

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "sum_q10 <= 117_300 and n_canon in 10..=20 are exact in IEEE-754 f32"
)]
fn seg20_canonical_entropy_bits(sum_q10: i32, n_canon: u8) -> f32 {
    let n_u = usize::from(n_canon);
    let h_bits = (SEG20_LOG2_N[n_u] - (sum_q10 as f32) / (f32::from(n_canon) * 1024.0)).max(0.0);
    (h_bits * 100.0).round() / 100.0
}

#[inline]
const fn is_order_promoting_code(code: usize) -> i32 {
    if code < 20 && ((ORDER_PROMOTING_AA_MASK >> code) & 1) != 0 {
        1
    } else {
        0
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "ctx.seq_len_u16: u16 bounds 1-based positions i + 1 <= u16::MAX"
)]
pub(super) fn append_seg_idr_topology_spans(
    ctx: &MatureChainIdrScanCtx<'_>,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(ctx.seq_len_u16).min(ctx.residues.len());
    let mature_start = ctx.mature_start;
    if seq_len.saturating_sub(mature_start) < SEG_IDR_WINDOW {
        return;
    }
    let mut counts = [0u8; 20];
    let mut n_canon = 0u8;
    let mut sum_q10 = 0i32;
    let mut kd_sum = 0i32;
    for &r in &ctx.residues[mature_start..mature_start + SEG_IDR_WINDOW] {
        let idx = usize::from(r.as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        if idx < 20 {
            let c = usize::from(counts[idx]).min(SEG_IDR_WINDOW);
            sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c]);
            counts[idx] += 1;
            n_canon += 1;
        }
    }
    let mut raw_seg = Vec::new();
    if sum_q10 >= SEG20_LOW_COMPLEXITY_THRESHOLD_Q10[usize::from(n_canon)]
        && kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON * i32::from(n_canon)
    {
        push_or_merge_topology_span_with_gap(
            &mut raw_seg,
            TopologySpanKind::LowComplexityIdr,
            ResidueSpan1Based::new(
                (mature_start + 1) as u16,
                (mature_start + SEG_IDR_WINDOW) as u16,
            ),
            seg20_canonical_entropy_bits(sum_q10, n_canon),
            0,
            SpanPeakAggregation::Minimize,
        );
    }
    for i in (mature_start + SEG_IDR_WINDOW)..seq_len {
        let out_idx = usize::from(ctx.residues[i - SEG_IDR_WINDOW].as_u8() & 0x1F);
        let in_idx = usize::from(ctx.residues[i].as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
        if out_idx != in_idx {
            if out_idx < 20 {
                let c_out = usize::from(counts[out_idx]);
                counts[out_idx] = counts[out_idx].saturating_sub(1);
                sum_q10 -= i32::from(SEG20_ENTROPY_DELTA_Q10[c_out.saturating_sub(1)]);
                n_canon = n_canon.saturating_sub(1);
            }
            if in_idx < 20 {
                let c_in = usize::from(counts[in_idx]).min(SEG_IDR_WINDOW);
                sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                counts[in_idx] += 1;
                n_canon += 1;
            }
        }
        if sum_q10 >= SEG20_LOW_COMPLEXITY_THRESHOLD_Q10[usize::from(n_canon)]
            && kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON * i32::from(n_canon)
        {
            push_or_merge_topology_span_with_gap(
                &mut raw_seg,
                TopologySpanKind::LowComplexityIdr,
                ResidueSpan1Based::new((i + 2 - SEG_IDR_WINDOW) as u16, (i + 1) as u16),
                seg20_canonical_entropy_bits(sum_q10, n_canon),
                0,
                SpanPeakAggregation::Minimize,
            );
        }
    }
    let mut units = vec![IdrScoreUnit::Seg20EntropyBits; spans.len()];
    for span in raw_seg {
        push_clipped_idr_span(
            spans,
            &mut units,
            ctx.metal_exclusions,
            ResidueSpan1Based::from_span1(span.span),
            IdrWindowScore::Seg20MinEntropyBits(span.peak_score),
        );
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "ctx.seq_len_u16: u16 bounds 1-based positions i + 1 <= u16::MAX, and prop_sum in [-22_100, +24_675] is exact in IEEE-754 f32"
)]
pub(super) fn append_idr_propensity_topology_spans(
    ctx: &MatureChainIdrScanCtx<'_>,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(ctx.seq_len_u16).min(ctx.residues.len());
    let mature_start = ctx.mature_start;
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut prop_sum = 0i32;
    let mut order_cnt = 0i32;
    for &r in &ctx.residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        let code = usize::from(r.as_u8() & 0x1F);
        prop_sum += i32::from(TOP_IDP_MILLI_WEIGHTS_32[code]);
        order_cnt += is_order_promoting_code(code);
    }
    let mut raw_idr = Vec::new();
    if prop_sum >= IDR_PROPENSITY_THRESHOLD_MILLI && order_cnt <= IDR_MAX_ORDER_RESIDUES {
        push_or_merge_topology_span_with_gap(
            &mut raw_idr,
            TopologySpanKind::LowComplexityIdr,
            ResidueSpan1Based::new(
                (mature_start + 1) as u16,
                (mature_start + IDR_PROPENSITY_WINDOW) as u16,
            ),
            ((prop_sum as f32) / TOP_IDP_WINDOW_MILLI_DENOM * 1000.0).round() / 1000.0,
            IDR_GAP_BRIDGE_RESIDUES,
            SpanPeakAggregation::Maximize,
        );
    }
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let out_code = usize::from(ctx.residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F);
        let in_code = usize::from(ctx.residues[i].as_u8() & 0x1F);
        prop_sum += i32::from(TOP_IDP_MILLI_WEIGHTS_32[in_code])
            - i32::from(TOP_IDP_MILLI_WEIGHTS_32[out_code]);
        order_cnt += is_order_promoting_code(in_code) - is_order_promoting_code(out_code);
        if prop_sum >= IDR_PROPENSITY_THRESHOLD_MILLI && order_cnt <= IDR_MAX_ORDER_RESIDUES {
            push_or_merge_topology_span_with_gap(
                &mut raw_idr,
                TopologySpanKind::LowComplexityIdr,
                ResidueSpan1Based::new((i + 2 - IDR_PROPENSITY_WINDOW) as u16, (i + 1) as u16),
                ((prop_sum as f32) / TOP_IDP_WINDOW_MILLI_DENOM * 1000.0).round() / 1000.0,
                IDR_GAP_BRIDGE_RESIDUES,
                SpanPeakAggregation::Maximize,
            );
        }
    }
    // Pre-existing Fallback1d IDR spans in `spans` came from `append_seg_idr_topology_spans`
    // (`Seg20EntropyBits`); mutable per-span tracking guarantees deterministic first-promotion
    // to `TopIdp25Propensity` and strict `max` aggregation on any subsequent TOP-IDP25 merge.
    let mut units = vec![IdrScoreUnit::Seg20EntropyBits; spans.len()];
    for span in raw_idr {
        push_clipped_idr_span(
            spans,
            &mut units,
            ctx.metal_exclusions,
            ResidueSpan1Based::from_span1(span.span),
            IdrWindowScore::TopIdp25MaxPropensity(span.peak_score),
        );
    }
}

pub(super) fn trim_coiled_coil_terminal_pg_overhangs(
    residues: &[Residue],
    spans: &mut [TopologySpanDto],
) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "COILED_COIL_MIN_SPAN_LEN == 14 fits in u16"
    )]
    let min_cc_len = COILED_COIL_MIN_SPAN_LEN as u16;
    for span in spans
        .iter_mut()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
    {
        while span.span.len_u16() > min_cc_len {
            let s_pos = span.span.start_1based();
            let idx = usize::from(s_pos.saturating_sub(1));
            if residues
                .get(idx)
                .is_some_and(|&r| matches!(r, Residue::P | Residue::G))
                && let Some(next_span) =
                    ConstructSpan1::from_raw_1based(s_pos.saturating_add(1), span.span.end_1based())
            {
                span.span = next_span;
            } else {
                break;
            }
        }
        while span.span.len_u16() > min_cc_len {
            let e_pos = span.span.end_1based();
            let idx = usize::from(e_pos.saturating_sub(1));
            if residues
                .get(idx)
                .is_some_and(|&r| matches!(r, Residue::P | Residue::G))
                && let Some(next_span) = ConstructSpan1::from_raw_1based(
                    span.span.start_1based(),
                    e_pos.saturating_sub(1),
                )
            {
                span.span = next_span;
            } else {
                break;
            }
        }
    }
}

fn push_clipped_idr_span(
    spans: &mut Vec<TopologySpanDto>,
    units: &mut Vec<IdrScoreUnit>,
    extra_idr_exclusions: &[ResidueSpan1Based],
    candidate: ResidueSpan1Based,
    score: IdrWindowScore,
) {
    const MIN_IDR_SPAN_LEN_U16: u16 = 20;

    if candidate.len() < MIN_IDR_SPAN_LEN_U16 {
        return;
    }

    let mut exclusions: Vec<ResidueSpan1Based> = spans
        .iter()
        .filter(|s| {
            matches!(
                s.kind,
                TopologySpanKind::TransmembraneHelix | TopologySpanKind::CoiledCoil
            )
        })
        .map(|s| ResidueSpan1Based::from_span1(s.span))
        .collect();
    exclusions.extend_from_slice(extra_idr_exclusions);

    let mut fragments = vec![candidate];
    for &excl in &exclusions {
        let mut next = Vec::with_capacity(fragments.len() + 1);
        for frag in fragments {
            if !frag.overlaps(excl) {
                next.push(frag);
                continue;
            }
            if frag.start_pos < excl.start_pos {
                let left = ResidueSpan1Based::new(frag.start_pos, excl.start_pos.saturating_sub(1));
                if left.len() >= MIN_IDR_SPAN_LEN_U16 {
                    next.push(left);
                }
            }
            if frag.end_pos > excl.end_pos {
                let right = ResidueSpan1Based::new(excl.end_pos.saturating_add(1), frag.end_pos);
                if right.len() >= MIN_IDR_SPAN_LEN_U16 {
                    next.push(right);
                }
            }
        }
        fragments = next;
        if fragments.is_empty() {
            return;
        }
    }

    for frag in fragments {
        if frag.len() >= MIN_IDR_SPAN_LEN_U16 {
            insert_or_bridge_idr_fragment(spans, units, &exclusions, frag, score);
        }
    }
}

fn insert_or_bridge_idr_fragment(
    spans: &mut Vec<TopologySpanDto>,
    units: &mut Vec<IdrScoreUnit>,
    exclusions: &[ResidueSpan1Based],
    frag: ResidueSpan1Based,
    score: IdrWindowScore,
) {
    for (existing, unit_slot) in spans.iter_mut().zip(units.iter_mut()) {
        if existing.kind != TopologySpanKind::LowComplexityIdr
            || existing.provenance != Some(DisorderSpanProvenance::Fallback1d)
        {
            continue;
        }
        if frag.start_pos
            <= existing
                .span
                .end_1based()
                .saturating_add(IDR_GAP_BRIDGE_RESIDUES + 1)
            && frag.end_pos.saturating_add(IDR_GAP_BRIDGE_RESIDUES + 1)
                >= existing.span.start_1based()
        {
            let merged = ResidueSpan1Based::new(
                existing.span.start_1based().min(frag.start_pos),
                existing.span.end_1based().max(frag.end_pos),
            );
            if !exclusions.iter().any(|&excl| merged.overlaps(excl))
                && let Some(merged_span) = merged.to_span1()
            {
                existing.span = merged_span;
                match (*unit_slot, score) {
                    (IdrScoreUnit::Seg20EntropyBits, IdrWindowScore::Seg20MinEntropyBits(bits)) => {
                        if bits < existing.peak_score {
                            existing.peak_score = bits;
                        }
                    }
                    (
                        IdrScoreUnit::TopIdp25Propensity,
                        IdrWindowScore::TopIdp25MaxPropensity(prop),
                    ) => {
                        if prop > existing.peak_score {
                            existing.peak_score = prop;
                        }
                    }
                    (
                        IdrScoreUnit::Seg20EntropyBits,
                        IdrWindowScore::TopIdp25MaxPropensity(prop),
                    ) => {
                        // Deterministic unit promotion without cross-unit numeric comparison.
                        existing.peak_score = prop;
                        *unit_slot = IdrScoreUnit::TopIdp25Propensity;
                    }
                    (IdrScoreUnit::TopIdp25Propensity, IdrWindowScore::Seg20MinEntropyBits(_)) => {
                        // Preserve existing TOP-IDP25 propensity unit without cross-unit comparison.
                    }
                }
                return;
            }
        }
    }
    if let Some(span) = frag.to_span1() {
        spans.push(TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span,
            peak_score: score.value(),
            provenance: Some(DisorderSpanProvenance::Fallback1d),
            oligomer_state: None,
            heptad_stutters: None,
        });
        units.push(score.unit());
    }
}

/// Decomposed 1D intrinsic-disorder component spans and per-residue continuous window scores
/// produced directly from the peer-reviewed `SEG-20` (Wootton & Federhen 1993) and `TOP-IDP25`
/// (Campen et al. 2008) sliding-window evaluators (`INV-IDR-PROPENSITY-SEPARATION-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct IdrComponentProfile {
    /// Merged `SEG-20` non-hydrophobic low-complexity spans (`1`-based closed; `peak_score` = min entropy in bits).
    pub seg20_spans: Vec<TopologySpanDto>,
    /// Merged `TOP-IDP25` disorder-propensity spans (`1`-based closed; `peak_score` = max mean propensity).
    pub top_idp25_spans: Vec<TopologySpanDto>,
    /// Per-residue maximum `SEG-20` canonical entropy deficit (`log2(n_canon) - H(n_canon)` over non-hydrophobic windows with `n_canon >= 10`, `0.0` outside mature chain or on `X`-dominated windows).
    pub seg20_score: Vec<f32>,
    /// Per-residue maximum `TOP-IDP25` mean window propensity (`prop_sum / 25_000.0`, on the exact
    /// Campen et al. 2008 Table 2 scale in `[-0.884, +0.987]`, `0.0` outside mature chain).
    pub top_idp25_score: Vec<f32>,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sum_q10 <= 117_300 and n_canon in 10..=20 are exact in IEEE-754 f32"
)]
fn fill_seg20_continuous_scores(residues: &[Residue], mature_start: usize, out: &mut [f32]) {
    let seq_len = residues.len().min(out.len());
    if seq_len.saturating_sub(mature_start) < SEG_IDR_WINDOW {
        return;
    }
    let mut counts = [0u8; 20];
    let mut n_canon = 0u8;
    let mut sum_q10 = 0i32;
    let mut kd_sum = 0i32;
    for &r in &residues[mature_start..mature_start + SEG_IDR_WINDOW] {
        let idx = usize::from(r.as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        if idx < 20 {
            let c = usize::from(counts[idx]).min(SEG_IDR_WINDOW);
            sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c]);
            counts[idx] += 1;
            n_canon += 1;
        }
    }
    let record_window =
        |win_start: usize, win_end: usize, s_q10: i32, kd: i32, canon: u8, dst: &mut [f32]| {
            if canon < SEG20_MIN_CANONICAL_RESIDUES
                || kd >= SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON * i32::from(canon)
            {
                return;
            }
            let deficit = ((s_q10 as f32) / (f32::from(canon) * 1024.0)).max(0.0);
            for slot in &mut dst[win_start..win_end] {
                if deficit > *slot {
                    *slot = deficit;
                }
            }
        };
    record_window(
        mature_start,
        mature_start + SEG_IDR_WINDOW,
        sum_q10,
        kd_sum,
        n_canon,
        out,
    );
    for i in (mature_start + SEG_IDR_WINDOW)..seq_len {
        let out_idx = usize::from(residues[i - SEG_IDR_WINDOW].as_u8() & 0x1F);
        let in_idx = usize::from(residues[i].as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
        if out_idx != in_idx {
            if out_idx < 20 {
                let c_out = usize::from(counts[out_idx]);
                counts[out_idx] = counts[out_idx].saturating_sub(1);
                sum_q10 -= i32::from(SEG20_ENTROPY_DELTA_Q10[c_out.saturating_sub(1)]);
                n_canon = n_canon.saturating_sub(1);
            }
            if in_idx < 20 {
                let c_in = usize::from(counts[in_idx]).min(SEG_IDR_WINDOW);
                sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                counts[in_idx] += 1;
                n_canon += 1;
            }
        }
        record_window(i + 1 - SEG_IDR_WINDOW, i + 1, sum_q10, kd_sum, n_canon, out);
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "prop_sum in [-22_100, +24_675] is exact in IEEE-754 f32"
)]
fn fill_top_idp25_continuous_scores(residues: &[Residue], mature_start: usize, out: &mut [f32]) {
    let seq_len = residues.len().min(out.len());
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut prop_sum = 0i32;
    for &r in &residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        prop_sum += i32::from(TOP_IDP_MILLI_WEIGHTS_32[usize::from(r.as_u8() & 0x1F)]);
    }
    let record_window = |win_start: usize, win_end: usize, p_sum: i32, dst: &mut [f32]| {
        let score = (p_sum as f32) / TOP_IDP_WINDOW_MILLI_DENOM;
        for slot in &mut dst[win_start..win_end] {
            if score > *slot {
                *slot = score;
            }
        }
    };
    record_window(
        mature_start,
        mature_start + IDR_PROPENSITY_WINDOW,
        prop_sum,
        out,
    );
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let out_code = usize::from(residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F);
        let in_code = usize::from(residues[i].as_u8() & 0x1F);
        prop_sum += i32::from(TOP_IDP_MILLI_WEIGHTS_32[in_code])
            - i32::from(TOP_IDP_MILLI_WEIGHTS_32[out_code]);
        record_window(i + 1 - IDR_PROPENSITY_WINDOW, i + 1, prop_sum, out);
    }
}

/// Evaluates the decomposed 1D intrinsic-disorder component spans (`SEG-20` and `TOP-IDP25`)
/// alongside per-residue continuous window scores using the exact production
/// `MatureChainIdrScanCtx` rules (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
#[must_use]
pub fn eval_idr_component_profile(
    slice: crate::types::PolypeptideSlice<'_>,
) -> IdrComponentProfile {
    let residues = slice.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    let sp_end = super::topology::signal_peptide_cleavage_pos(slice).map_or(0usize, usize::from);
    let mature_start = sp_end.min(seq_len);
    let seq_len_u16 = u16::try_from(seq_len).unwrap_or(u16::MAX);
    let ctx = MatureChainIdrScanCtx {
        residues: &residues[..seq_len],
        mature_start,
        seq_len_u16,
        metal_exclusions: &[],
    };

    let mut seg20_spans = Vec::new();
    let mut top_idp25_spans = Vec::new();
    append_seg_idr_topology_spans(&ctx, &mut seg20_spans);
    append_idr_propensity_topology_spans(&ctx, &mut top_idp25_spans);

    let mut seg20_score = vec![0.0f32; seq_len];
    let mut top_idp25_score = vec![f32::NEG_INFINITY; seq_len];
    fill_seg20_continuous_scores(&residues[..seq_len], mature_start, &mut seg20_score);
    fill_top_idp25_continuous_scores(&residues[..seq_len], mature_start, &mut top_idp25_score);
    for v in &mut top_idp25_score {
        if !v.is_finite() {
            *v = 0.0;
        }
    }

    IdrComponentProfile {
        seg20_spans,
        top_idp25_spans,
        seg20_score,
        top_idp25_score,
    }
}
