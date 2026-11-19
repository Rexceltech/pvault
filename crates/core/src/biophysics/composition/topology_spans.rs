//! 1-based construct topology span ADTs, Harbury coiled-coil oligomerization / stutter trackers,
//! Eisenberg amphipathic moments, and `SEG20` / `TOP-IDP25` / polar-sticker IDR span scanners.

use super::super::{KYTE_DOOLITTLE_TENTHS_32, KYTE_DOOLITTLE_TM_WINDOW, Residue};
use super::topology::{
    COILED_COIL_28_THRESHOLD, COILED_COIL_WINDOW, KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS,
    LUPAS_MTIDK_PHASE_LUT, SEG_IDR_WINDOW, SEG20_ENTROPY_DELTA_Q10, SEG20_LOW_COMPLEXITY_SUM_Q10,
};
use crate::types::ConstructSpan1;
use serde::{Deserialize, Serialize};

/// Closed 4-variant classification for 1-based closed `[start_pos, end_pos]` construct topology spans
/// (`size_of::<Option<TopologySpanKind>>() == 1`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

/// 1-based closed residue interval `span` (`ConstructSpan1`) merged across adjacent or overlapping
/// windows of the same [`TopologySpanKind`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopologySpanDto {
    pub kind: TopologySpanKind,
    pub span: ConstructSpan1,
    pub peak_score: f32,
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

/// Shared scan context for mature-chain intrinsic disorder (`SEG20`, `TOP-IDP25`, and polar-sticker)
/// sliding-window evaluators (`seq_len_u16` bounded at the type level to `<= u16::MAX`).
pub(super) struct MatureChainIdrScanCtx<'a> {
    pub(super) residues: &'a [Residue],
    pub(super) mature_start: usize,
    pub(super) seq_len_u16: u16,
    pub(super) metal_exclusions: &'a [ResidueSpan1Based],
}

fn push_or_merge_topology_span_with_gap(
    spans: &mut Vec<TopologySpanDto>,
    kind: TopologySpanKind,
    window: ResidueSpan1Based,
    score: f32,
    max_gap: u16,
) {
    if let Some(last) = spans.iter_mut().rev().find(|s| s.kind == kind)
        && window.start_pos
            <= last
                .span
                .end_1based()
                .saturating_add(max_gap.saturating_add(1))
    {
        if let Some(merged) = ConstructSpan1::from_raw_1based(
            last.span.start_1based(),
            last.span.end_1based().max(window.end_pos),
        ) {
            last.span = merged;
        }
        if score > last.peak_score {
            last.peak_score = score;
        }
        return;
    }
    if let Some(span) = window.to_span1() {
        spans.push(TopologySpanDto {
            kind,
            span,
            peak_score: score,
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

fn push_or_merge_tm_topology_span(
    spans: &mut Vec<TopologySpanDto>,
    window: ResidueSpan1Based,
    score: f32,
) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "2 * KYTE_DOOLITTLE_TM_WINDOW == 38 fits in u16"
    )]
    let max_single_tm_len = (2 * KYTE_DOOLITTLE_TM_WINDOW) as u16;
    if let Some(last) = spans
        .iter_mut()
        .rev()
        .find(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        && window.start_pos <= last.span.end_1based().saturating_add(1)
        && window
            .end_pos
            .saturating_sub(last.span.start_1based())
            .saturating_add(1)
            <= max_single_tm_len
    {
        if let Some(merged) = ConstructSpan1::from_raw_1based(
            last.span.start_1based(),
            last.span.end_1based().max(window.end_pos),
        ) {
            last.span = merged;
        }
        if score > last.peak_score {
            last.peak_score = score;
        }
        return;
    }
    if let Some(span) = window.to_span1() {
        spans.push(TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span,
            peak_score: score,
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
}

/// Maximum 19-aa Kyte-Doolittle sum in tenths (`2.20 * 190 == 418`) where interior charged-pair
/// rejection applies (`INV-WAVE5-TM-CHARGED-GUARD-1`). Genuine multi-leucine transmembrane helices
/// with mean hydropathy `>= 2.20` always pass.
const KD_TM_CHARGED_GUARD_CEILING_TENTHS: i32 = 418;

#[inline]
fn is_globular_charged_beta_strand_window(window: &[Residue], kd_sum_tenths: i32) -> bool {
    if kd_sum_tenths >= KD_TM_CHARGED_GUARD_CEILING_TENTHS
        || window.len() < KYTE_DOOLITTLE_TM_WINDOW
    {
        return false;
    }
    let interior = &window[1..KYTE_DOOLITTLE_TM_WINDOW - 1];
    let mut interior_charged = 0u8;
    for &r in interior {
        if matches!(r, Residue::D | Residue::E | Residue::K | Residue::R) {
            interior_charged += 1;
            if interior_charged >= 2 {
                return true;
            }
        }
    }
    false
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "seq_len_u16: u16 bounds all 1-based positions i + 1 <= u16::MAX, and 19-aa kd_sum in [-855, 855] is exact in IEEE-754 f32"
)]
pub(super) fn append_tm_topology_spans(
    residues: &[Residue],
    mature_start: usize,
    seq_len_u16: u16,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(seq_len_u16).min(residues.len());
    if seq_len.saturating_sub(mature_start) < KYTE_DOOLITTLE_TM_WINDOW {
        return;
    }
    let mut kd_sum = 0i32;
    let first_win = &residues[mature_start..mature_start + KYTE_DOOLITTLE_TM_WINDOW];
    for &r in first_win {
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(r.as_u8() & 0x1F)]);
    }
    if kd_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS
        && !is_globular_charged_beta_strand_window(first_win, kd_sum)
    {
        push_or_merge_tm_topology_span(
            spans,
            ResidueSpan1Based::new(
                (mature_start + 1) as u16,
                (mature_start + KYTE_DOOLITTLE_TM_WINDOW) as u16,
            ),
            ((kd_sum as f32) / 190.0 * 100.0).round() / 100.0,
        );
    }
    for i in (mature_start + KYTE_DOOLITTLE_TM_WINDOW)..seq_len {
        let win_start = i + 1 - KYTE_DOOLITTLE_TM_WINDOW;
        let out_r = residues[i - KYTE_DOOLITTLE_TM_WINDOW];
        let in_r = residues[i];
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(in_r.as_u8() & 0x1F)])
            - i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(out_r.as_u8() & 0x1F)]);
        if kd_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS
            && !is_globular_charged_beta_strand_window(&residues[win_start..=i], kd_sum)
        {
            push_or_merge_tm_topology_span(
                spans,
                ResidueSpan1Based::new((win_start + 1) as u16, (i + 1) as u16),
                ((kd_sum as f32) / 190.0 * 100.0).round() / 100.0,
            );
        }
    }
}

/// Sliding 28-residue heptad ring + Harbury oligomer/stutter tracker for `TopologySpanKind::CoiledCoil`.
struct CoiledCoilSpanTracker {
    ring: [u8; COILED_COIL_WINDOW],
    ring_pos: usize,
    pos_mod7: usize,
    win_len: usize,
    phase_sum: [i16; 7],
    active_phase: usize,
    core_counts: CoiledCoilCoreCounts,
}

impl CoiledCoilSpanTracker {
    const fn new() -> Self {
        Self {
            ring: [0u8; COILED_COIL_WINDOW],
            ring_pos: 0,
            pos_mod7: 0,
            win_len: 0,
            phase_sum: [0i16; 7],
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

    #[inline]
    fn step_residue(&mut self, r: Residue) {
        let code = r.as_u8() & 0x1F;
        let in_rot = &LUPAS_MTIDK_PHASE_LUT[usize::from(code)][self.pos_mod7];
        if self.win_len < COILED_COIL_WINDOW {
            self.ring[self.ring_pos] = code;
            for (slot, &v) in self.phase_sum.iter_mut().zip(in_rot.iter()) {
                *slot += i16::from(v);
            }
            self.ring_pos += 1;
            self.win_len += 1;
            if self.ring_pos == COILED_COIL_WINDOW {
                self.ring_pos = 0;
            }
        } else {
            let out_code = self.ring[self.ring_pos];
            let out_rot = &LUPAS_MTIDK_PHASE_LUT[usize::from(out_code)][self.pos_mod7];
            self.ring[self.ring_pos] = code;
            for ((slot, &in_v), &out_v) in self
                .phase_sum
                .iter_mut()
                .zip(in_rot.iter())
                .zip(out_rot.iter())
            {
                *slot += i16::from(in_v) - i16::from(out_v);
            }
            self.ring_pos += 1;
            if self.ring_pos == COILED_COIL_WINDOW {
                self.ring_pos = 0;
            }
        }
        self.pos_mod7 = if self.pos_mod7 == 6 {
            0
        } else {
            self.pos_mod7 + 1
        };
    }

    fn emit_if_active(
        &mut self,
        residues: &[Residue],
        window: ResidueSpan1Based,
        spans: &mut Vec<TopologySpanDto>,
    ) {
        if self.win_len < COILED_COIL_WINDOW {
            return;
        }
        let mut best_phase = 0usize;
        let mut max_p = self.phase_sum[0];
        for (p, &val) in self.phase_sum.iter().enumerate().skip(1) {
            if val > max_p {
                max_p = val;
                best_phase = p;
            }
        }
        if max_p < COILED_COIL_28_THRESHOLD {
            return;
        }
        let score = f32::from(max_p);
        if let Some(last) = spans
            .iter_mut()
            .rev()
            .find(|s| s.kind == TopologySpanKind::CoiledCoil)
            && window.start_pos <= last.span.end_1based().saturating_add(1)
        {
            if best_phase != self.active_phase && max_p >= self.phase_sum[self.active_phase] + 16 {
                last.heptad_stutters = Some(last.heptad_stutters.unwrap_or(0).saturating_add(1));
                self.active_phase = best_phase;
            }
            let prev_end_idx = usize::from(last.span.end_1based());
            let new_end = last.span.end_1based().max(window.end_pos);
            if let Some(merged) = ConstructSpan1::from_raw_1based(last.span.start_1based(), new_end)
            {
                last.span = merged;
            }
            self.core_counts.accumulate_range(
                residues,
                prev_end_idx,
                usize::from(new_end),
                self.active_phase,
            );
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
    if seq_len < COILED_COIL_WINDOW {
        return;
    }
    let mut tracker = CoiledCoilSpanTracker::new();
    for (idx, &r) in residues[..seq_len].iter().enumerate() {
        tracker.step_residue(r);
        if idx + 1 >= COILED_COIL_WINDOW {
            let window =
                ResidueSpan1Based::new((idx + 2 - COILED_COIL_WINDOW) as u16, (idx + 1) as u16);
            tracker.emit_if_active(residues, window, spans);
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

/// Bitmask of polar/coil/charged residues (`D, E, G, K, N, P, Q, R, S, T`) for Uversky polar/sticker IDRs.
const POLAR_COIL_CHARGED_AA_MASK: u32 = (1 << 2)
    | (1 << 3)
    | (1 << 5)
    | (1 << 8)
    | (1 << 11)
    | (1 << 12)
    | (1 << 13)
    | (1 << 14)
    | (1 << 15)
    | (1 << 16);

/// Bitmask of strong aliphatic/buried-core residues (`C, I, L, M, V, W`).
const STRONG_ALIPHATIC_CORE_AA_MASK: u32 =
    (1 << 1) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 18);

/// Bitmask of helix/strand-breaking residues (`G, P`).
const HELIX_BREAKER_PG_AA_MASK: u32 = (1 << 5) | (1 << 12);

/// Eisenberg et al. (*J. Mol. Biol.* 1984, Table 1) normalized consensus hydrophobicity scale
/// indexed by `Residue::as_u8() & 0x1F` (`INV-WAVE3-POLAR-IDR-HELIX-VETO-4`).
const EISENBERG_1984_CONSENSUS_32: [f32; 32] = [
    0.62,  // 0: A
    0.29,  // 1: C
    -0.90, // 2: D
    -0.74, // 3: E
    1.19,  // 4: F
    0.48,  // 5: G
    -0.40, // 6: H
    1.38,  // 7: I
    -1.50, // 8: K
    1.06,  // 9: L
    0.64,  // 10: M
    -0.78, // 11: N
    0.12,  // 12: P
    -0.85, // 13: Q
    -2.53, // 14: R
    -0.18, // 15: S
    -0.05, // 16: T
    1.08,  // 17: V
    0.81,  // 18: W
    0.26,  // 19: Y
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

const IDR_PROPENSITY_WINDOW: usize = 25;
const IDR_PROPENSITY_THRESHOLD: i32 = 28;
const IDR_MAX_ORDER_RESIDUES: i32 = 5;
const IDR_GAP_BRIDGE_RESIDUES: u16 = 5;
/// Maximum 25-residue Kyte-Doolittle sum in tenths (`<= -0.85` mean KD, Uversky 2000 `h <= 0.405`)
/// for polar/polyampholytic/aromatic-sticker IDRs (`INV-WAVE3-POLAR-IDR-HELIX-VETO-4`).
const POLAR_IDR_MAX_KD_SUM_TENTHS: i32 = -212;
const POLAR_IDR_MIN_POLAR_RESIDUES: i32 = 16;
const POLAR_IDR_MAX_STRONG_ALIPHATIC: i32 = 4;
const POLAR_IDR_MAX_ORDER_RESIDUES: i32 = 7;
const POLAR_IDR_HELIX_VETO_MAX_PG: i32 = 2;
const POLAR_IDR_BETA_VETO_MIN_STRONG_CORE: i32 = 3;
const POLAR_IDR_HELIX_MOMENT_VETO: f32 = 0.30;
/// Maximum 20-residue Kyte-Doolittle sum (in tenths, `< +1.00` mean KD) permitted for a `SEG20`
/// low-complexity window to qualify as a polar/non-hydrophobic IDR rather than a hydrophobic
/// homopolymer (`LLLLLLLL...`).
const SEG20_MAX_HYDROPHOBIC_KD_TENTHS: i32 = 200;

#[inline]
const fn mask_indicator_code(mask: u32, code: usize) -> i32 {
    if code < 20 && ((mask >> code) & 1) != 0 {
        1
    } else {
        0
    }
}

#[inline]
const fn is_order_promoting_code(code: usize) -> i32 {
    mask_indicator_code(ORDER_PROMOTING_AA_MASK, code)
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "k is bounded to 0..25 and IDR_PROPENSITY_WINDOW == 25 fits exactly in IEEE-754 f32"
)]
fn eisenberg_moments_25(window: &[Residue]) -> (f32, f32) {
    let step_rad = 100.0_f32.to_radians();
    let mut sum_cos = 0.0_f32;
    let mut sum_sin = 0.0_f32;
    let mut sum_alt_180 = 0.0_f32;
    for (k, &res) in window.iter().take(IDR_PROPENSITY_WINDOW).enumerate() {
        let h = EISENBERG_1984_CONSENSUS_32[usize::from(res.as_u8() & 0x1F)];
        let (sin_k, cos_k) = (step_rad * (k as f32)).sin_cos();
        sum_cos += h * cos_k;
        sum_sin += h * sin_k;
        sum_alt_180 += if (k & 1) == 0 { h } else { -h };
    }
    let inv_len = 1.0_f32 / (IDR_PROPENSITY_WINDOW as f32);
    (
        sum_cos.hypot(sum_sin) * inv_len,
        sum_alt_180.abs() * inv_len,
    )
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "ctx.seq_len_u16: u16 bounds 1-based positions i + 1 <= u16::MAX, and sum_q10 <= 20 * 5_865 = 117_300 < 2^24 is exact in IEEE-754 f32"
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
    let mut sum_q10 = 0i32;
    let mut kd_sum = 0i32;
    for &r in &ctx.residues[mature_start..mature_start + SEG_IDR_WINDOW] {
        let idx = usize::from(r.as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        if idx < 20 {
            let c = usize::from(counts[idx]).min(SEG_IDR_WINDOW);
            sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c]);
            counts[idx] += 1;
        }
    }
    let mut raw_seg = Vec::new();
    if sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 && kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS {
        let h_bits = (4.321_928 - (sum_q10 as f32) / (20.0 * 1024.0)).max(0.0);
        push_or_merge_topology_span_with_gap(
            &mut raw_seg,
            TopologySpanKind::LowComplexityIdr,
            ResidueSpan1Based::new(
                (mature_start + 1) as u16,
                (mature_start + SEG_IDR_WINDOW) as u16,
            ),
            (h_bits * 100.0).round() / 100.0,
            0,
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
            }
            if in_idx < 20 {
                let c_in = usize::from(counts[in_idx]).min(SEG_IDR_WINDOW);
                sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                counts[in_idx] += 1;
            }
        }
        if sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 && kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS {
            let h_bits = (4.321_928 - (sum_q10 as f32) / (20.0 * 1024.0)).max(0.0);
            push_or_merge_topology_span_with_gap(
                &mut raw_seg,
                TopologySpanKind::LowComplexityIdr,
                ResidueSpan1Based::new((i + 2 - SEG_IDR_WINDOW) as u16, (i + 1) as u16),
                (h_bits * 100.0).round() / 100.0,
                0,
            );
        }
    }
    for span in raw_seg {
        push_clipped_idr_span(
            spans,
            ctx.metal_exclusions,
            ResidueSpan1Based::from_span1(span.span),
            span.peak_score,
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
            );
        }
    }
    for span in raw_idr {
        push_clipped_idr_span(
            spans,
            ctx.metal_exclusions,
            ResidueSpan1Based::from_span1(span.span),
            span.peak_score,
        );
    }
}

#[derive(Copy, Clone, Default)]
struct PolarStickerWindowState {
    kd_sum: i32,
    polar_cnt: i32,
    strong_core_cnt: i32,
    order_cnt: i32,
    pg_cnt: i32,
}

impl PolarStickerWindowState {
    #[inline]
    fn add(&mut self, code: usize, sign: i32) {
        self.kd_sum += sign * i32::from(KYTE_DOOLITTLE_TENTHS_32[code]);
        self.polar_cnt += sign * mask_indicator_code(POLAR_COIL_CHARGED_AA_MASK, code);
        self.strong_core_cnt += sign * mask_indicator_code(STRONG_ALIPHATIC_CORE_AA_MASK, code);
        self.order_cnt += sign * is_order_promoting_code(code);
        self.pg_cnt += sign * mask_indicator_code(HELIX_BREAKER_PG_AA_MASK, code);
    }

    #[inline]
    fn qualifies(self, window: &[Residue]) -> bool {
        if self.kd_sum > POLAR_IDR_MAX_KD_SUM_TENTHS
            || self.polar_cnt < POLAR_IDR_MIN_POLAR_RESIDUES
            || self.strong_core_cnt > POLAR_IDR_MAX_STRONG_ALIPHATIC
            || self.order_cnt > POLAR_IDR_MAX_ORDER_RESIDUES
        {
            return false;
        }
        if self.pg_cnt <= POLAR_IDR_HELIX_VETO_MAX_PG {
            let (mu_helix_100, mu_sheet_180) = eisenberg_moments_25(window);
            if mu_helix_100 >= POLAR_IDR_HELIX_MOMENT_VETO
                || (self.strong_core_cnt >= POLAR_IDR_BETA_VETO_MIN_STRONG_CORE
                    && mu_sheet_180 >= POLAR_IDR_HELIX_MOMENT_VETO)
            {
                return false;
            }
        }
        true
    }

    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "polar_cnt is in 0..=25 and IDR_PROPENSITY_WINDOW == 25 fits exactly in IEEE-754 f32"
    )]
    fn score(self) -> f32 {
        ((self.polar_cnt as f32) / (IDR_PROPENSITY_WINDOW as f32) * 100.0).round() / 100.0
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "ctx.seq_len_u16: u16 bounds 1-based positions i + 1 <= u16::MAX"
)]
pub(super) fn append_polar_sticker_idr_topology_spans(
    ctx: &MatureChainIdrScanCtx<'_>,
    spans: &mut Vec<TopologySpanDto>,
) {
    let seq_len = usize::from(ctx.seq_len_u16).min(ctx.residues.len());
    let mature_start = ctx.mature_start;
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut state = PolarStickerWindowState::default();
    for &r in &ctx.residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        state.add(usize::from(r.as_u8() & 0x1F), 1);
    }
    let mut raw_idr = Vec::new();
    if state.qualifies(&ctx.residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW]) {
        push_or_merge_topology_span_with_gap(
            &mut raw_idr,
            TopologySpanKind::LowComplexityIdr,
            ResidueSpan1Based::new(
                (mature_start + 1) as u16,
                (mature_start + IDR_PROPENSITY_WINDOW) as u16,
            ),
            state.score(),
            IDR_GAP_BRIDGE_RESIDUES,
        );
    }
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let win_start = i + 1 - IDR_PROPENSITY_WINDOW;
        state.add(
            usize::from(ctx.residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F),
            -1,
        );
        state.add(usize::from(ctx.residues[i].as_u8() & 0x1F), 1);
        if state.qualifies(&ctx.residues[win_start..=i]) {
            push_or_merge_topology_span_with_gap(
                &mut raw_idr,
                TopologySpanKind::LowComplexityIdr,
                ResidueSpan1Based::new((win_start + 1) as u16, (i + 1) as u16),
                state.score(),
                IDR_GAP_BRIDGE_RESIDUES,
            );
        }
    }
    for span in raw_idr {
        push_clipped_idr_span(
            spans,
            ctx.metal_exclusions,
            ResidueSpan1Based::from_span1(span.span),
            span.peak_score,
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
    extra_idr_exclusions: &[ResidueSpan1Based],
    candidate: ResidueSpan1Based,
    score: f32,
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
            insert_or_bridge_idr_fragment(spans, &exclusions, frag, score);
        }
    }
}

fn insert_or_bridge_idr_fragment(
    spans: &mut Vec<TopologySpanDto>,
    exclusions: &[ResidueSpan1Based],
    frag: ResidueSpan1Based,
    score: f32,
) {
    for existing in spans
        .iter_mut()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
    {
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
                if score > existing.peak_score {
                    existing.peak_score = score;
                }
                return;
            }
        }
    }
    if let Some(span) = frag.to_span1() {
        spans.push(TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span,
            peak_score: score,
            oligomer_state: None,
            heptad_stutters: None,
        });
    }
}

/// Decomposed 1D intrinsic-disorder component spans and per-residue continuous window scores
/// produced directly from the canonical `SEG-20`, `TOP-IDP25`, and Uversky `polar_sticker`
/// sliding-window evaluators (`INV-IDR-PROPENSITY-SEPARATION-1`, `INV-WAVE3-POLAR-IDR-HELIX-VETO-4`).
#[derive(Clone, Debug, PartialEq)]
pub struct IdrComponentProfile {
    /// Merged `SEG-20` non-hydrophobic low-complexity spans (`1`-based closed).
    pub seg20_spans: Vec<TopologySpanDto>,
    /// Merged `TOP-IDP25` disorder-propensity spans (`1`-based closed).
    pub top_idp25_spans: Vec<TopologySpanDto>,
    /// Merged Uversky polar/sticker IDR spans (`1`-based closed, after Eisenberg amphipathic vetoes).
    pub polar_sticker_spans: Vec<TopologySpanDto>,
    /// Per-residue maximum `SEG-20` entropy deficit (`(4.321928 - H_20).max(0.0)` over non-hydrophobic windows, `0.0` outside mature chain).
    pub seg20_score: Vec<f32>,
    /// Per-residue maximum `TOP-IDP25` mean window propensity (`prop_sum / 25.0`, clamped to `[-6.0, 4.0]`, `0.0` outside mature chain).
    pub top_idp25_score: Vec<f32>,
    /// Per-residue maximum `polar_sticker` normalized score (`polar_cnt / 25.0` gated by exact composition/amphipathic checks, else hydropathy-deficit continuous proxy in `[0.0, 1.0]`).
    pub polar_sticker_score: Vec<f32>,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "sum_q10 <= 117_300 and window counts <= 25 are exact in IEEE-754 f32"
)]
fn fill_seg20_continuous_scores(residues: &[Residue], mature_start: usize, out: &mut [f32]) {
    let seq_len = residues.len().min(out.len());
    if seq_len.saturating_sub(mature_start) < SEG_IDR_WINDOW {
        return;
    }
    let mut counts = [0u8; 20];
    let mut sum_q10 = 0i32;
    let mut kd_sum = 0i32;
    for &r in &residues[mature_start..mature_start + SEG_IDR_WINDOW] {
        let idx = usize::from(r.as_u8() & 0x1F);
        kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        if idx < 20 {
            let c = usize::from(counts[idx]).min(SEG_IDR_WINDOW);
            sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c]);
            counts[idx] += 1;
        }
    }
    let record_window = |win_start: usize, win_end: usize, s_q10: i32, kd: i32, dst: &mut [f32]| {
        if kd >= SEG20_MAX_HYDROPHOBIC_KD_TENTHS {
            return;
        }
        let deficit = ((s_q10 as f32) / (20.0 * 1024.0)).max(0.0);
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
            }
            if in_idx < 20 {
                let c_in = usize::from(counts[in_idx]).min(SEG_IDR_WINDOW);
                sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                counts[in_idx] += 1;
            }
        }
        record_window(i + 1 - SEG_IDR_WINDOW, i + 1, sum_q10, kd_sum, out);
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

#[expect(
    clippy::cast_precision_loss,
    reason = "polar_cnt in 0..=25 and kd_sum in [-1125, +1125] are exact in IEEE-754 f32"
)]
fn fill_polar_sticker_continuous_scores(
    residues: &[Residue],
    mature_start: usize,
    out: &mut [f32],
) {
    let seq_len = residues.len().min(out.len());
    if seq_len.saturating_sub(mature_start) < IDR_PROPENSITY_WINDOW {
        return;
    }
    let mut state = PolarStickerWindowState::default();
    for &r in &residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        state.add(usize::from(r.as_u8() & 0x1F), 1);
    }
    let eval_window = |st: PolarStickerWindowState, win: &[Residue]| -> f32 {
        let base_polar = (st.polar_cnt as f32) / (IDR_PROPENSITY_WINDOW as f32);
        let hydro_factor = ((-st.kd_sum as f32) / 1125.0).clamp(0.0, 1.0);
        if st.qualifies(win) {
            0.5 + 0.5 * base_polar
        } else {
            0.5 * base_polar * hydro_factor
        }
    };
    let s0 = eval_window(
        state,
        &residues[mature_start..mature_start + IDR_PROPENSITY_WINDOW],
    );
    for slot in &mut out[mature_start..mature_start + IDR_PROPENSITY_WINDOW] {
        *slot = slot.max(s0);
    }
    for i in (mature_start + IDR_PROPENSITY_WINDOW)..seq_len {
        let win_start = i + 1 - IDR_PROPENSITY_WINDOW;
        state.add(
            usize::from(residues[i - IDR_PROPENSITY_WINDOW].as_u8() & 0x1F),
            -1,
        );
        state.add(usize::from(residues[i].as_u8() & 0x1F), 1);
        let sc = eval_window(state, &residues[win_start..=i]);
        for slot in &mut out[win_start..=i] {
            if sc > *slot {
                *slot = sc;
            }
        }
    }
}

/// Evaluates the decomposed 1D intrinsic-disorder component spans (`SEG-20`, `TOP-IDP25`, and
/// `polar_sticker`) alongside per-residue continuous window scores using the exact production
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
    let mut polar_sticker_spans = Vec::new();
    append_seg_idr_topology_spans(&ctx, &mut seg20_spans);
    append_idr_propensity_topology_spans(&ctx, &mut top_idp25_spans);
    append_polar_sticker_idr_topology_spans(&ctx, &mut polar_sticker_spans);

    let mut seg20_score = vec![0.0f32; seq_len];
    let mut top_idp25_score = vec![f32::NEG_INFINITY; seq_len];
    let mut polar_sticker_score = vec![0.0f32; seq_len];
    fill_seg20_continuous_scores(&residues[..seq_len], mature_start, &mut seg20_score);
    fill_top_idp25_continuous_scores(&residues[..seq_len], mature_start, &mut top_idp25_score);
    for v in &mut top_idp25_score {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    fill_polar_sticker_continuous_scores(
        &residues[..seq_len],
        mature_start,
        &mut polar_sticker_score,
    );

    IdrComponentProfile {
        seg20_spans,
        top_idp25_spans,
        polar_sticker_spans,
        seg20_score,
        top_idp25_score,
        polar_sticker_score,
    }
}
