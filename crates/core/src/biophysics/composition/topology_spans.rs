//! 1-based construct topology span ADTs, Harbury coiled-coil oligomerization / stutter trackers,
//! and peer-reviewed `SEG20` (Wootton & Federhen 1993) / `TOP-IDP25` (Campen et al. 2008) IDR span scanners.

use super::super::{KYTE_DOOLITTLE_TENTHS_32, Residue};
use super::topology::{
    ActiveCoiledCoilWindow, COILED_COIL_SHORT_WINDOW, COILED_COIL_STUTTER_HYSTERESIS_Q8,
    COILED_COIL_WINDOW, CoiledCoilDualWindowStepper, SEG_IDR_WINDOW, SEG20_ENTROPY_DELTA_Q10,
    SEG20_LOG2_N, SEG20_LOW_COMPLEXITY_THRESHOLD_Q10, SEG20_MIN_CANONICAL_RESIDUES,
    visit_hessa_tm_spans_residues,
};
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

/// Closed 2-variant provenance classification for `TopologySpanKind::LowComplexityIdr` spans
/// (`size_of::<Option<DisorderSpanProvenance>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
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

/// Incremental Harbury (1993) / Woolfson `LOGICOIL` `a` and `d` core residue counter
/// across merged coiled-coil windows (`INV-CC-HARBURY-OLIGOMER-STUTTER-2`).
#[derive(Copy, Clone, Default)]
struct CoiledCoilCoreCounts {
    iv_at_a: u16,
    l_at_a: u16,
    n_at_a: u16,
    iv_at_d: u16,
    l_at_d: u16,
}

impl CoiledCoilCoreCounts {
    #[inline]
    fn accumulate_range(
        &mut self,
        residues: &[Residue],
        start_idx: usize,
        end_idx: usize,
        phase: usize,
    ) {
        let clamped_end = end_idx.min(residues.len());
        if start_idx >= clamped_end {
            return;
        }
        for (idx, &r) in residues
            .iter()
            .enumerate()
            .take(clamped_end)
            .skip(start_idx)
        {
            let reg = (idx + phase) % 7;
            let code = r.as_u8() & 0x1F;
            if reg == 0 {
                if code == 7 || code == 17 {
                    self.iv_at_a = self.iv_at_a.saturating_add(1);
                } else if code == 9 {
                    self.l_at_a = self.l_at_a.saturating_add(1);
                } else if code == 11 {
                    self.n_at_a = self.n_at_a.saturating_add(1);
                }
            } else if reg == 3 {
                if code == 7 || code == 17 {
                    self.iv_at_d = self.iv_at_d.saturating_add(1);
                } else if code == 9 {
                    self.l_at_d = self.l_at_d.saturating_add(1);
                }
            }
        }
    }

    #[inline]
    #[must_use]
    const fn classify(self) -> CoiledCoilOligomerState {
        if self.l_at_a > self.l_at_d && self.iv_at_d > self.iv_at_a {
            CoiledCoilOligomerState::Tetramer
        } else if self.iv_at_a >= 2 && self.iv_at_d >= 2 && self.n_at_a == 0 {
            CoiledCoilOligomerState::Trimer
        } else {
            CoiledCoilOligomerState::ParallelDimer
        }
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

/// Sliding dual-window (`28 aa` / `21 aa`) heptad ring + Harbury oligomer/stutter tracker for `TopologySpanKind::CoiledCoil`.
struct CoiledCoilSpanTracker {
    stepper: CoiledCoilDualWindowStepper,
    active_phase: usize,
    core_counts: CoiledCoilCoreCounts,
}

impl CoiledCoilSpanTracker {
    const fn new() -> Self {
        Self {
            stepper: CoiledCoilDualWindowStepper::new(),
            active_phase: 0,
            core_counts: CoiledCoilCoreCounts {
                iv_at_a: 0,
                l_at_a: 0,
                n_at_a: 0,
                iv_at_d: 0,
                l_at_d: 0,
            },
        }
    }

    fn emit_active(
        &mut self,
        residues: &[Residue],
        active: ActiveCoiledCoilWindow,
        window: ResidueSpan1Based,
        spans: &mut Vec<TopologySpanDto>,
    ) {
        let best_phase = active.phase;
        let denom = if active.win_len == COILED_COIL_WINDOW {
            40.0_f32
        } else {
            30.0_f32
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "weighted_q8 in [3486, 20_000] is exact in IEEE-754 f32; exp(w / (denom*256)) is normalized Lupas geometric mean"
        )]
        let score = (((active.weighted_q8 as f32) / (denom * 256.0)).exp() * 100.0).round() / 100.0;
        if let Some(last) = spans
            .iter_mut()
            .rev()
            .find(|s| s.kind == TopologySpanKind::CoiledCoil)
            && window.start_pos <= last.span.end_1based().saturating_add(1)
        {
            if active.win_len == COILED_COIL_WINDOW
                && best_phase != self.active_phase
                && active.weighted_q8
                    >= self.stepper.weighted_28_at_phase(self.active_phase)
                        + COILED_COIL_STUTTER_HYSTERESIS_Q8
            {
                last.heptad_stutters = Some(last.heptad_stutters.unwrap_or(0).saturating_add(1));
                self.active_phase = best_phase;
            }
            let old_start = last.span.start_1based();
            let new_start = old_start.min(window.start_pos);
            let prev_end_idx = usize::from(last.span.end_1based());
            let new_end = last.span.end_1based().max(window.end_pos);
            if let Some(merged) = ConstructSpan1::from_raw_1based(new_start, new_end) {
                last.span = merged;
            }
            if new_start < old_start {
                self.core_counts.accumulate_range(
                    residues,
                    usize::from(new_start.saturating_sub(1)),
                    usize::from(old_start.saturating_sub(1)),
                    self.active_phase,
                );
            }
            if usize::from(new_end) > prev_end_idx {
                self.core_counts.accumulate_range(
                    residues,
                    prev_end_idx,
                    usize::from(new_end),
                    self.active_phase,
                );
            }
            if score > last.peak_score {
                last.peak_score = score;
            }
            last.oligomer_state = Some(self.core_counts.classify());
        } else if let Some(span) = window.to_span1() {
            self.active_phase = best_phase;
            self.core_counts = CoiledCoilCoreCounts::default();
            self.core_counts.accumulate_range(
                residues,
                usize::from(window.start_pos.saturating_sub(1)),
                usize::from(window.end_pos),
                best_phase,
            );
            spans.push(TopologySpanDto {
                kind: TopologySpanKind::CoiledCoil,
                span,
                peak_score: score,
                provenance: None,
                oligomer_state: Some(self.core_counts.classify()),
                heptad_stutters: Some(0),
            });
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "seq_len_u16: u16 bounds idx + 1 <= u16::MAX across the slice"
)]
pub(super) fn append_coiled_coil_topology_spans(
    residues: &[Residue],
    seq_len_u16: u16,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(seq_len_u16).min(residues.len());
    if seq_len < COILED_COIL_SHORT_WINDOW {
        return;
    }
    let mut tracker = CoiledCoilSpanTracker::new();
    for (idx, &r) in residues[..seq_len].iter().enumerate() {
        if let Some(active) = tracker.stepper.step(r.as_u8()) {
            let window =
                ResidueSpan1Based::new((idx + 2 - active.win_len) as u16, (idx + 1) as u16);
            tracker.emit_active(residues, active, window, spans);
        }
    }
}

/// Campen et al. (2008) `TOP-IDP` / Uversky charge-hydropathy intrinsic disorder propensity weights
/// indexed by `Residue::as_u8() & 0x1F` (`INV-IDR-PROPENSITY-SEPARATION-1`).
///
/// Order-promoting core residues (`W, F, Y, C, I, L, M, V`) carry negative weights (`-6..-2`);
/// disorder-promoting coil/proline/polar residues (`P = +4`, `S, T, G, E, Q = +2`, `D, K, R, A = +1`)
/// carry positive weights.
const TOP_IDP_PROPENSITY_WEIGHTS_32: [i8; 32] = [
    1,  // 0: A
    -5, // 1: C
    1,  // 2: D
    2,  // 3: E
    -5, // 4: F
    2,  // 5: G
    0,  // 6: H
    -4, // 7: I
    1,  // 8: K
    -3, // 9: L
    -3, // 10: M
    0,  // 11: N
    4,  // 12: P
    2,  // 13: Q
    1,  // 14: R
    2,  // 15: S
    2,  // 16: T
    -2, // 17: V
    -6, // 18: W
    -4, // 19: Y
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Bitmask of order-promoting hydrophobic/aromatic/cysteine core residues (`C, F, I, L, M, V, W, Y`).
const ORDER_PROMOTING_AA_MASK: u32 =
    (1 << 1) | (1 << 4) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 18) | (1 << 19);

const IDR_PROPENSITY_WINDOW: usize = 25;
const IDR_PROPENSITY_THRESHOLD: i32 = 28;
const IDR_MAX_ORDER_RESIDUES: i32 = 5;
const IDR_GAP_BRIDGE_RESIDUES: u16 = 5;
/// Per-canonical-residue Kyte-Doolittle tenths ceiling (`< +1.00` mean KD over canonical residues,
/// matching `200` at `n_canon == 20`) preventing hydrophobic homopolymers (`LLLL...`, `L_10 X_10`)
/// from being misclassified as polar `SEG20` low-complexity IDRs.
const SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON: i32 = 10;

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
    reason = "ctx.seq_len_u16: u16 bounds 1-based positions i + 1 <= u16::MAX, and prop_sum in [-150, +100] is exact in IEEE-754 f32"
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
        prop_sum += i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[code]);
        order_cnt += is_order_promoting_code(code);
    }
    let mut raw_idr = Vec::new();
    if prop_sum >= IDR_PROPENSITY_THRESHOLD && order_cnt <= IDR_MAX_ORDER_RESIDUES {
        push_or_merge_topology_span_with_gap(
            &mut raw_idr,
            TopologySpanKind::LowComplexityIdr,
            ResidueSpan1Based::new(
                (mature_start + 1) as u16,
                (mature_start + IDR_PROPENSITY_WINDOW) as u16,
            ),
            ((prop_sum as f32) / (IDR_PROPENSITY_WINDOW as f32) * 100.0).round() / 100.0,
            IDR_GAP_BRIDGE_RESIDUES,
            SpanPeakAggregation::Maximize,
        );
    }
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let out_code = usize::from(ctx.residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F);
        let in_code = usize::from(ctx.residues[i].as_u8() & 0x1F);
        prop_sum += i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[in_code])
            - i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[out_code]);
        order_cnt += is_order_promoting_code(in_code) - is_order_promoting_code(out_code);
        if prop_sum >= IDR_PROPENSITY_THRESHOLD && order_cnt <= IDR_MAX_ORDER_RESIDUES {
            push_or_merge_topology_span_with_gap(
                &mut raw_idr,
                TopologySpanKind::LowComplexityIdr,
                ResidueSpan1Based::new((i + 2 - IDR_PROPENSITY_WINDOW) as u16, (i + 1) as u16),
                ((prop_sum as f32) / (IDR_PROPENSITY_WINDOW as f32) * 100.0).round() / 100.0,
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
        reason = "COILED_COIL_WINDOW == 28 fits in u16"
    )]
    let min_cc_len = COILED_COIL_WINDOW as u16;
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
    /// Per-residue maximum `TOP-IDP25` mean window propensity (`prop_sum / 25.0`, clamped to `[-6.0, 4.0]`, `0.0` outside mature chain).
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
    reason = "prop_sum in [-150, +100] and IDR_PROPENSITY_WINDOW == 25 are exact in IEEE-754 f32"
)]
fn fill_top_idp25_continuous_scores(residues: &[Residue], mature_start: usize, out: &mut [f32]) {
    let seq_len = residues.len().min(out.len());
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut prop_sum = 0i32;
    for &r in &residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        prop_sum += i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[usize::from(r.as_u8() & 0x1F)]);
    }
    let record_window = |win_start: usize, win_end: usize, p_sum: i32, dst: &mut [f32]| {
        let score = (p_sum as f32) / (IDR_PROPENSITY_WINDOW as f32);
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
        prop_sum += i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[in_code])
            - i32::from(TOP_IDP_PROPENSITY_WEIGHTS_32[out_code]);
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
