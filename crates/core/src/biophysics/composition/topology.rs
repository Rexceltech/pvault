//! Construct-topology predictors:
//! - Two-tier N-terminal secretory signal peptide detection: curated `UniProt` Swiss-Prot `FT SIGNAL`
//!   override (`SignalPeptideOverride::Curated`) or canonical von Heijne (1985, 1986) `[-13..+2]`
//!   Euk/Pro Signal Peptidase I PSSM + Bendtsen et al. (2004) D-score / C-score separation with
//!   Hessa (2007) Type-II signal-anchor rejection.
//! - Biological translocon $\alpha$-helical transmembrane insertion free energy $\Delta G_{\text{app}}$
//!   (Hessa et al., 2007 *Nature* 450:1026-1030, $L \in \{19..=23\}$, primary initiation at
//!   $\le 0.00\text{ kcal/mol}$ and Fig. 4 cooperative multi-pass bound $\le +2.00\text{ kcal/mol}$).
//!   Covers Sec61-inserted $\alpha$-helical TM domains only (excludes outer-membrane $\beta$-barrel OMPs).
//! - Delorenzi & Speed (2002) `MARCOIL-64` MRF-HMM coiled coils and 20-aa Wootton-Federhen `SEG20` IDR tracts.

use super::super::{KYTE_DOOLITTLE_TENTHS_32, Residue};
use super::terminal::{unpack_tail_w40, visit_packed_5bit_codes};
use super::topology_luts::{
    HESSA_C0, HESSA_COS_100, HESSA_DG_MCAL, HESSA_LEN_CORR_MCAL, HESSA_SIN_100,
    HESSA_TM_COOP_THRESHOLD_MCAL, HESSA_TM_INIT_THRESHOLD_MCAL, HESSA_TM_MAX_LEN, HESSA_TM_MIN_LEN,
    VON_HEIJNE_EUK_PSSM, VON_HEIJNE_PRO_PSSM,
};
pub(in crate::biophysics) use super::topology_luts::{
    HESSA_LEN_CORR_FLOOR_MCAL, HESSA_MIN_DG_FLOOR_MCAL,
};
use crate::packed::packed_5bit_byte_len;
use crate::types::SequenceTermini;
use core::num::NonZeroU16;
use serde::{Deserialize, Serialize};

/// Minimum full-chain length (`35` aa) required to classify an N-terminal hydrophobic leader
/// as a cleavable secretory signal peptide rather than a short standalone hydrophobic peptide.
pub const MIN_SIGNAL_PEPTIDE_SEQ_LEN: usize = 35;

/// Maximum 1-based signal peptide cleavage end position (`48` aa) scanned by the von Heijne (1986)
/// `[-13..+2]` Signal Peptidase I PSSM (`INV-SP-VON-HEIJNE-PSSM-1`).
pub const SP_SCAN_WINDOW: usize = 48;

/// Bounded N-terminal unpack window (`64` aa, 1 cache line) covering both PSSM position `+2` at
/// 0-based index `SP_SCAN_WINDOW + 1 = 49` and Hessa Type-II signal-anchor continuation windows
/// extending past `c + 3` (`<= 52`) without over-reading short `35..64` aa packed sequences.
pub const SP_UNPACK_WINDOW: usize = 64;

/// Canonical 28-residue (`4 × 7` heptad) reference window width for Lupas `COILS` (`MTIDK`) constants.
pub const COILED_COIL_WINDOW: usize = 28;
/// Canonical 21-residue (`3 × 7` heptad) reference window width for legacy Lupas (1996) constants.
pub const COILED_COIL_SHORT_WINDOW: usize = 21;
/// Exact minimum residue stride (`15` aa) between consecutive non-overlapping `MARCOIL` coiled-coil
/// segments (`COILED_COIL_MIN_SPAN_LEN = 14` plus at least `1` non-coiled-coil separator residue).
pub const COILED_COIL_MIN_REPEAT_STEP: usize =
    super::super::coiled_coil_hmm::COILED_COIL_MIN_SPAN_LEN + 1;

/// Exact tight lower bound on sequence length (`u16`) required for [`count_coiled_coils_28`] /
/// [`count_coiled_coils_28_packed`] to report at least `count` non-overlapping coiled-coil segments
/// (`INV-CC-MARCOIL-SOUND-LEN-5`): `0` for `count == 0`, and `14 + (count - 1) * 15 = 15 * count - 1`
/// for `count >= 1` (`14` for `1`, `29` for `2`, `44` for `3`, max `3824` for `255`).
///
/// Simultaneously a provably sound lower bound for legacy on-disk Lupas Section 6 `.pvault` files
/// (`15 * count - 1 <= 22 * count - 1` for all `count >= 1`).
#[inline]
#[must_use]
pub const fn min_seq_len_for_coiled_coils(count: u8) -> u16 {
    if count == 0 {
        0
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "COILED_COIL_MIN_SPAN_LEN (14) and COILED_COIL_MIN_REPEAT_STEP (15) fit in u16; max result 14 + 254 * 15 = 3824 <= u16::MAX"
        )]
        let min_span = super::super::coiled_coil_hmm::COILED_COIL_MIN_SPAN_LEN as u16;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "COILED_COIL_MIN_REPEAT_STEP (15) fits in u16"
        )]
        let step = COILED_COIL_MIN_REPEAT_STEP as u16;
        min_span.saturating_add(((count - 1) as u16).saturating_mul(step))
    }
}

/// Canonical 20-residue sliding window width for Wootton-Federhen `SEG` low-complexity / IDR detection.
pub const SEG_IDR_WINDOW: usize = 20;

/// Minimum `Q10` (`1024 × sum(c_a * log2(c_a))`) threshold (`43,457`, corresponding to
/// $H_{20} \le 2.20\text{ bits}$) for classifying a 20-residue window as low-complexity / intrinsically disordered.
pub const SEG20_LOW_COMPLEXITY_SUM_Q10: i32 = 43_457;

/// Closed 2-variant provenance tag distinguishing curated `UniProt` Swiss-Prot `FT SIGNAL`
/// annotations from de novo von Heijne (1986) PSSM predictions (`size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SignalPeptideProvenance {
    Curated = 1,
    Predicted = 2,
}

const _: () = assert!(core::mem::size_of::<SignalPeptideProvenance>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SignalPeptideProvenance>>() == 1);

impl SignalPeptideProvenance {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Curated => "curated",
            Self::Predicted => "predicted",
        }
    }
}

/// Authoritative signal peptide evaluation mode passed into terminus-gated topology and construct
/// audit routines (`INV-SP-CURATED-HYDRATION-PARITY`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SignalPeptideOverride {
    /// Evaluate intact-N-terminus von Heijne (1986) `[-13..+2]` PSSM + tripartite D-score.
    #[default]
    Predicted,
    /// Authoritative neural `PVTOPO01 v2` Sec/SPI prediction (`RM-176`):
    /// preserves canonical recombinant expression leaders (`pelB`/`OmpA`/`IgK`/`gp67`/`melittin`/
    /// `MFα`), post-tag misordered SP localization (`INV-SEAM-4`), and `.pdom`/disulfide clamping
    /// (`PredictedSpClampPolicy`), while substituting the neural Sec/SPI decision for legacy 1D
    /// `SignalP-HMM` whenever no canonical recombinant leader matches.
    NeuralPredicted { cleavage_end: Option<NonZeroU16> },
    /// Authoritative curated `UniProt` Swiss-Prot `FT SIGNAL` status.
    ///
    /// When `has_signal_peptide == true` and `cleavage_end == None` (e.g., `FT SIGNAL 1..?` or
    /// hydrated from a curated vault where Section 6 persists only the 1-bit SP flag), cleavage
    /// localization falls back to conditional cleavage-site MLE (thresholded von Heijne, else
    /// unthresholded SPase-I PSSM argmax) while preserving `has_signal_peptide == true`.
    Curated {
        has_signal_peptide: bool,
        cleavage_end: Option<NonZeroU16>,
    },
}

impl SignalPeptideOverride {
    #[inline]
    #[must_use]
    pub const fn provenance(self) -> SignalPeptideProvenance {
        match self {
            Self::Predicted | Self::NeuralPredicted { .. } => SignalPeptideProvenance::Predicted,
            Self::Curated { .. } => SignalPeptideProvenance::Curated,
        }
    }

    /// Constructs a neural `PVTOPO01 v2` prediction override (`None` = absent, `Some(end)` = active
    /// Sec/SPI cleavage end in 1-based coordinates).
    #[inline]
    #[must_use]
    pub const fn neural_predicted(cleavage_end: Option<u16>) -> Self {
        let nz = match cleavage_end {
            Some(v) => NonZeroU16::new(v),
            None => None,
        };
        Self::NeuralPredicted { cleavage_end: nz }
    }

    #[inline]
    #[must_use]
    pub const fn curated_flag(has_signal_peptide: bool) -> Self {
        Self::Curated {
            has_signal_peptide,
            cleavage_end: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn curated_with_end(has_signal_peptide: bool, cleavage_end: u16) -> Self {
        Self::Curated {
            has_signal_peptide,
            cleavage_end: NonZeroU16::new(cleavage_end),
        }
    }
}

/// Cohesive resolved N-terminal signal peptide status produced by [`resolve_signal_peptide_residues`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSignalPeptide {
    pub has_signal_peptide: bool,
    pub cleavage_end: u16,
    pub provenance: SignalPeptideProvenance,
}

/// Cohesive construct-topology evaluation result (`INV-TOPOLOGY-2B-SENTINEL-1`, `INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstructTopologyMetrics {
    /// `true` iff a cleavable N-terminal secretory signal peptide (`seq_len >= 35`, intact N-terminus) is present.
    pub has_signal_peptide: bool,
    /// 1-based end residue (`15..=48` predicted or curated `FT SIGNAL` end; `0` when absent or unlocalized).
    pub signal_peptide_end: u16,
    /// Exact non-overlapping Hessa et al. (2007) $\alpha$-helical TM segment count on the mature chain.
    pub tm_helices: u8,
    /// Exact non-overlapping `MARCOIL-64` MRF-HMM coiled-coil segment count (`0..=255`).
    pub coiled_coils: u8,
    /// Exact residue length (`0..=65535`) of the longest contiguous Wootton-Federhen `SEG` 20-aa disordered region.
    pub longest_idr: u16,
}

impl ConstructTopologyMetrics {
    /// Packs `(tm_helices, coiled_coils, has_signal_peptide)` into `topology_q: u8` with saturation
    /// sentinels `15` (`tm_helices >= 15`) and `7` (`coiled_coils >= 7`) (`INV-TOPOLOGY-2B-SENTINEL-1`).
    #[inline]
    #[must_use]
    pub const fn pack_topology_q(self) -> u8 {
        crate::types::pack_topology_q(self.tm_helices, self.coiled_coils, self.has_signal_peptide)
    }

    /// Packs `longest_idr` (`u16`) into `longest_idr: u8` with saturation sentinel `255` (`longest_idr >= 255`).
    #[inline]
    #[must_use]
    pub const fn pack_longest_idr_q(self) -> u8 {
        if self.longest_idr >= crate::types::TOPOLOGY_IDR_SENTINEL as u16 {
            crate::types::TOPOLOGY_IDR_SENTINEL
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "longest_idr < 255 guarantees exact fit in u8"
            )]
            let out = self.longest_idr as u8;
            out
        }
    }
}

// ---------------------------------------------------------------------------
// Hessa et al. (2007) Nature 450:1026-1030 Delta-G_app Transmembrane Kernel
// ---------------------------------------------------------------------------

/// Power-of-two cumulative prefix-sum ring capacity (`32 > HESSA_TM_MAX_LEN = 23`) so every ring
/// index compiles to bitwise `& 31` instead of non-power-of-two `% 24` integer divisions.
const HESSA_RING_LEN: usize = 32;
const HESSA_RING_MASK: usize = HESSA_RING_LEN - 1;
/// Number of flanking helix residues excluded from the interior core lower-bound excess (`k in 5..(L - 5)`).
const HESSA_CORE_FLANK: usize = 5;

/// Linear shift (`300 mcal/aa`) applied to `HESSA_MIN_DG_FLOOR_MCAL` to flatten the length
/// correction across `L in 19..=23` into a 34-mcal band (`5670..=5704`) for single-pass pre-gating.
pub(in crate::biophysics) const HESSA_SHIFTED_FLOOR_STEP_MCAL: i32 = 300;

/// Exact minimum shifted length offset $\min_{L \in 19..=23} (300 L + \text{HESSA\_LEN\_CORR\_FLOOR\_MCAL}[L - 19]) = 5670$.
pub(in crate::biophysics) const HESSA_SHIFTED_FLOOR_OFFSET_MIN_MCAL: i32 = 5670;

/// Shifted per-residue lower bound `HESSA_MIN_DG_FLOOR_MCAL[c] - 300` (`64 B`, 1 cache line)
/// fused into `scan_composition_hydro_and_tm_gate` for zero-FN cytosolic TM pre-gating.
pub(in crate::biophysics) const HESSA_SHIFTED_FLOOR_32: [i16; 32] = {
    let mut table = [0i16; 32];
    let mut c = 0usize;
    while c < 32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "HESSA_MIN_DG_FLOOR_MCAL[c] in [-460, 688], shifted by -300 -> [-760, 388] fits in i16"
        )]
        {
            table[c] = (HESSA_MIN_DG_FLOOR_MCAL[c] as i32 - HESSA_SHIFTED_FLOOR_STEP_MCAL) as i16;
        }
        c += 1;
    }
    table
};

/// Minimum non-negative interior-helix (`k in 5..(L - 5)`) excess free energy over
/// `HESSA_MIN_DG_FLOOR_MCAL[c]` across all `L in 19..=23` (`64 B`, 1 cache line), raising random
/// window lower bounds above `+2000 mcal` for single-pass cooperative pruning with zero FN.
pub(in crate::biophysics) const HESSA_CORE_EXTRA_MCAL: [i16; 32] = {
    let mut extra = [0i16; 32];
    let mut c = 0usize;
    while c < 32 {
        let floor = HESSA_MIN_DG_FLOOR_MCAL[c] as i32;
        let mut min_delta = i32::MAX;
        let mut l_idx = 0usize;
        while l_idx < 5 {
            let len = HESSA_TM_MIN_LEN + l_idx;
            let mut k = HESSA_CORE_FLANK;
            while k < len - HESSA_CORE_FLANK {
                let d = HESSA_DG_MCAL[l_idx][k][c] as i32 - floor;
                if d < min_delta {
                    min_delta = d;
                }
                k += 1;
            }
            l_idx += 1;
        }
        if min_delta < 0 {
            min_delta = 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "min_delta in [0, 1500] fits strictly in i16"
        )]
        {
            extra[c] = min_delta as i16;
        }
        c += 1;
    }
    extra
};

// Compile-time mathematical soundness proofs for all Hessa ring and lower-bound invariants.
const _: () = {
    const HESSA_LENS_I32: [i32; 5] = [19, 20, 21, 22, 23];
    assert!(HESSA_RING_LEN.is_power_of_two() && HESSA_RING_LEN > HESSA_TM_MAX_LEN);
    let mut l_idx = 0usize;
    while l_idx < 5 {
        let len = HESSA_TM_MIN_LEN + l_idx;
        assert!(HESSA_LEN_CORR_FLOOR_MCAL[l_idx] <= HESSA_LEN_CORR_MCAL[l_idx]);
        let shifted_offset = HESSA_SHIFTED_FLOOR_STEP_MCAL * HESSA_LENS_I32[l_idx]
            + HESSA_LEN_CORR_FLOOR_MCAL[l_idx];
        assert!(HESSA_SHIFTED_FLOOR_OFFSET_MIN_MCAL <= shifted_offset);
        let mut c = 0usize;
        while c < 32 {
            assert!(HESSA_CORE_EXTRA_MCAL[c] >= 0);
            let mut k = 0usize;
            while k < len {
                assert!(HESSA_MIN_DG_FLOOR_MCAL[c] <= HESSA_DG_MCAL[l_idx][k][c]);
                if k >= HESSA_CORE_FLANK && k < len - HESSA_CORE_FLANK {
                    assert!(
                        (HESSA_MIN_DG_FLOOR_MCAL[c] as i32) + (HESSA_CORE_EXTRA_MCAL[c] as i32)
                            <= (HESSA_DG_MCAL[l_idx][k][c] as i32)
                    );
                }
                k += 1;
            }
            c += 1;
        }
        l_idx += 1;
    }
};

/// Sound single-pass Hessa transmembrane feasibility gate returned by
/// `scan_composition_hydro_and_tm_gate` (`size_of::<Option<HessaTmGate>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::biophysics) enum HessaTmGate {
    /// Sequence was not ruled out by the shifted-floor lower bound; execute exact Hessa scan.
    MayHaveTm = 1,
    /// Mathematically proven to contain zero `19..=23`-aa windows with $\Delta G_{\text{app}} \le 0$.
    ProvenAbsent = 2,
}

const _: () = assert!(core::mem::size_of::<HessaTmGate>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HessaTmGate>>() == 1);

/// Zero-copy element adapter allowing Hessa kernels to scan `&[Residue]` and `&[u8]` directly
/// under `unsafe_code = "deny"`.
trait HessaSeqElem: Copy {
    fn code_idx(self) -> usize;
}

impl HessaSeqElem for u8 {
    #[inline]
    fn code_idx(self) -> usize {
        usize::from(self & 0x1F)
    }
}

impl HessaSeqElem for Residue {
    #[inline]
    fn code_idx(self) -> usize {
        self.as_usize() & 0x1F
    }
}

/// Evaluates the non-negative Hessa hydrophobic-moment term
/// `HESSA_C0 * sqrt(dg_sin^2 + dg_cos^2)` in millicalories/mol using hardware `sqrtsd`
/// (`0` ULP delta vs `f32::hypot`, zero `libm` call).
#[inline]
fn hessa_moment_mcal<T: HessaSeqElem>(win: &[T], table: &[[i16; 32]; 23]) -> i32 {
    let mut dg_sin = 0.0f32;
    let mut dg_cos = 0.0f32;
    for (k, &elem) in win.iter().enumerate() {
        let mf = f32::from(table[k][elem.code_idx()]);
        dg_sin += mf * HESSA_SIN_100[k];
        dg_cos += mf * HESSA_COS_100[k];
    }
    let sin64 = f64::from(dg_sin);
    let cos64 = f64::from(dg_cos);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "|dg_sin|, |dg_cos| <= 23 * 1849 = 42_527 so sqrt(sin^2 + cos^2) <= 60_143 fits in finite normal f32 with 0 ULP delta vs f32::hypot"
    )]
    let norm = (sin64 * sin64 + cos64 * cos64).sqrt() as f32;
    let mu_mcal_f = HESSA_C0 * norm;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "mu_mcal_f is non-negative and bounded by ~16_266 mcal, well inside i32"
    )]
    let mu_mcal = mu_mcal_f.round() as i32;
    mu_mcal
}

#[inline]
fn hessa_window_dg_mcal_generic<T: HessaSeqElem>(seq: &[T], start: usize, len: usize) -> i32 {
    debug_assert!((HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN).contains(&len));
    debug_assert!(start + len <= seq.len());
    let l_idx = len - HESSA_TM_MIN_LEN;
    let table = &HESSA_DG_MCAL[l_idx];
    let win = &seq[start..start + len];
    let mut dg_sum = 0i32;
    for (k, &elem) in win.iter().enumerate() {
        dg_sum += i32::from(table[k][elem.code_idx()]);
    }
    dg_sum + hessa_moment_mcal(win, table) + HESSA_LEN_CORR_MCAL[l_idx]
}

/// Threshold-aware Hessa $\Delta G_{\text{app}}$ evaluator: checks the pure-integer base sum
/// `dg_sum + HESSA_LEN_CORR_MCAL[l_idx]` first and bails immediately when `base_dg > max_dg_mcal`
/// (sound because $\mu \ge 0$), returning `Some(dg)` iff exact `dg <= max_dg_mcal`.
#[inline]
fn hessa_window_dg_mcal_le_generic<T: HessaSeqElem>(
    seq: &[T],
    start: usize,
    len: usize,
    max_dg_mcal: i32,
) -> Option<i32> {
    debug_assert!((HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN).contains(&len));
    debug_assert!(start + len <= seq.len());
    let l_idx = len - HESSA_TM_MIN_LEN;
    let table = &HESSA_DG_MCAL[l_idx];
    let win = &seq[start..start + len];
    let mut dg_sum = 0i32;
    for (k, &elem) in win.iter().enumerate() {
        dg_sum += i32::from(table[k][elem.code_idx()]);
    }
    let base_dg = dg_sum + HESSA_LEN_CORR_MCAL[l_idx];
    if base_dg > max_dg_mcal {
        return None;
    }
    let total = base_dg + hessa_moment_mcal(win, table);
    (total <= max_dg_mcal).then_some(total)
}

/// Evaluates exact Hessa et al. (2007) $\Delta G_{\text{app}}(s, L)$ in millicalories/mol for a
/// 5-bit residue code window `codes[start..start + len]` (`len in 19..=23`).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn hessa_window_dg_mcal(codes: &[u8], start: usize, len: usize) -> i32 {
    hessa_window_dg_mcal_generic(codes, start, len)
}

/// Evaluates threshold-gated Hessa et al. (2007) $\Delta G_{\text{app}}(s, L) \le \text{max\_dg\_mcal}$
/// on a 5-bit residue code window `codes[start..start + len]` (`len in 19..=23`).
#[cfg(test)]
#[inline]
#[must_use]
pub(super) fn hessa_window_dg_mcal_le(
    codes: &[u8],
    start: usize,
    len: usize,
    max_dg_mcal: i32,
) -> Option<i32> {
    hessa_window_dg_mcal_le_generic(codes, start, len, max_dg_mcal)
}

/// Evaluates exact Hessa et al. (2007) $\Delta G_{\text{app}}$ in kcal/mol for an explicit
/// `19..=23`-residue helix window (returns `None` if `residues.len()` is outside `19..=23`).
#[must_use]
pub fn hessa_segment_dg_kcal(residues: &[Residue]) -> Option<f32> {
    let len = residues.len();
    if !(HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN).contains(&len) {
        return None;
    }
    let kcal = (hessa_window_dg_mcal_generic(residues, 0, len) as f32) / 1000.0;
    Some(kcal)
}

/// Emitted non-overlapping Hessa et al. (2007) $\alpha$-helical TM span (0-based within mature chain).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct HessaTmSpan {
    pub(super) start_0based: usize,
    pub(super) len: usize,
    pub(super) dg_mcal: i32,
}

#[derive(Copy, Clone, Debug)]
struct HessaTmCand {
    start: u16,
    len: u8,
    dg_mcal: i32,
}

/// Zero-truncation Small-Buffer-Optimized (SBO) hydrophobic island candidate buffer:
/// inline 64-slot stack storage (`0` heap allocations on all typical membrane proteins),
/// transparently spilling to a `Vec` only when a single contiguous hydrophobic island exceeds
/// `64` passing starts (`MAX_SEQ_LEN = 65,535` safe with zero truncation).
const INLINE_ISLAND_CAP: usize = 64;
const INLINE_PENDING_SPANS_CAP: usize = 16;

struct PendingTmSpans {
    inline: [HessaTmSpan; INLINE_PENDING_SPANS_CAP],
    inline_len: usize,
    spill: Vec<HessaTmSpan>,
}

impl PendingTmSpans {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [HessaTmSpan {
                start_0based: 0,
                len: 0,
                dg_mcal: 0,
            }; INLINE_PENDING_SPANS_CAP],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, span: HessaTmSpan) {
        if self.spill.is_empty() && self.inline_len < INLINE_PENDING_SPANS_CAP {
            self.inline[self.inline_len] = span;
            self.inline_len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.reserve(INLINE_PENDING_SPANS_CAP * 2);
                self.spill
                    .extend_from_slice(&self.inline[..self.inline_len]);
                self.inline_len = 0;
            }
            self.spill.push(span);
        }
    }

    #[inline]
    fn drain_into<F: FnMut(HessaTmSpan)>(&mut self, on_span: &mut F) {
        if self.spill.is_empty() {
            for &sp in &self.inline[..self.inline_len] {
                on_span(sp);
            }
            self.inline_len = 0;
        } else {
            for sp in self.spill.drain(..) {
                on_span(sp);
            }
        }
    }
}

struct HessaIslandBuf {
    inline: [HessaTmCand; INLINE_ISLAND_CAP],
    inline_len: usize,
    spill: Vec<HessaTmCand>,
}

impl HessaIslandBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [HessaTmCand {
                start: 0,
                len: 0,
                dg_mcal: 0,
            }; INLINE_ISLAND_CAP],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, cand: HessaTmCand) {
        if self.spill.is_empty() && self.inline_len < INLINE_ISLAND_CAP {
            self.inline[self.inline_len] = cand;
            self.inline_len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.reserve(INLINE_ISLAND_CAP * 2);
                self.spill
                    .extend_from_slice(&self.inline[..self.inline_len]);
                self.inline_len = 0;
            }
            self.spill.push(cand);
        }
    }

    #[inline]
    fn as_slice(&self) -> &[HessaTmCand] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            self.spill.as_slice()
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }
}

fn select_greedy_island_spans(
    island: &[HessaTmCand],
    active: &mut [bool],
    picked: &mut Vec<HessaTmSpan>,
) {
    loop {
        let mut best_idx: Option<usize> = None;
        let mut best_key = (i32::MAX, u16::MAX, u8::MAX);
        for (idx, c) in island.iter().enumerate() {
            if !active[idx] {
                continue;
            }
            let key = (c.dg_mcal, c.start, c.len);
            if key < best_key {
                best_key = key;
                best_idx = Some(idx);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        let win = island[idx];
        let ps = usize::from(win.start);
        let plen = usize::from(win.len);
        let pe = ps + plen - 1;
        picked.push(HessaTmSpan {
            start_0based: ps,
            len: plen,
            dg_mcal: win.dg_mcal,
        });
        for (k, c) in island.iter().enumerate() {
            if active[k] {
                let cs = usize::from(c.start);
                let ce = cs + usize::from(c.len) - 1;
                if cs <= pe && ce >= ps {
                    active[k] = false;
                }
            }
        }
    }
}

fn flush_hessa_island<F: FnMut(HessaTmSpan)>(island: &[HessaTmCand], on_span: &mut F) {
    if island.is_empty() {
        return;
    }
    if island.len() <= INLINE_ISLAND_CAP {
        let mut active = [true; INLINE_ISLAND_CAP];
        let mut picked = [HessaTmSpan {
            start_0based: 0,
            len: 0,
            dg_mcal: 0,
        }; 8];
        let mut picked_len = 0usize;
        let mut spill: Vec<HessaTmSpan> = Vec::new();
        loop {
            let mut best_idx: Option<usize> = None;
            let mut best_key = (i32::MAX, u16::MAX, u8::MAX);
            for (idx, c) in island.iter().enumerate() {
                if !active[idx] {
                    continue;
                }
                let key = (c.dg_mcal, c.start, c.len);
                if key < best_key {
                    best_key = key;
                    best_idx = Some(idx);
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let win = island[idx];
            let ps = usize::from(win.start);
            let plen = usize::from(win.len);
            let pe = ps + plen - 1;
            let span = HessaTmSpan {
                start_0based: ps,
                len: plen,
                dg_mcal: win.dg_mcal,
            };
            if spill.is_empty() && picked_len < picked.len() {
                picked[picked_len] = span;
                picked_len += 1;
            } else {
                if spill.is_empty() {
                    spill.extend_from_slice(&picked[..picked_len]);
                }
                spill.push(span);
            }
            for (k, c) in island.iter().enumerate() {
                if active[k] {
                    let cs = usize::from(c.start);
                    let ce = cs + usize::from(c.len) - 1;
                    if cs <= pe && ce >= ps {
                        active[k] = false;
                    }
                }
            }
        }
        if spill.is_empty() {
            let slice = &mut picked[..picked_len];
            slice.sort_unstable_by_key(|s| s.start_0based);
            for &sp in slice.iter() {
                on_span(sp);
            }
        } else {
            spill.sort_unstable_by_key(|s| s.start_0based);
            for sp in spill {
                on_span(sp);
            }
        }
        return;
    }
    let mut active = vec![true; island.len()];
    let mut picked = Vec::with_capacity(island.len() / HESSA_TM_MIN_LEN + 2);
    select_greedy_island_spans(island, &mut active, &mut picked);
    picked.sort_unstable_by_key(|s| s.start_0based);
    for sp in picked {
        on_span(sp);
    }
}

/// Returns `true` iff `sub` contains at least 2 canonical 20-AA residues with Wootton–Federhen
/// (1993) Shannon entropy $H(\text{sub}) \ge \text{SEG\_APPLICABILITY\_MIN\_ENTROPY\_BITS}$ (`0.50 bits`).
///
/// Evaluated lazily strictly on candidate windows passing Hessa $\Delta G_{\text{app}}$ using a
/// zero-allocation `[u8; 20]` stack histogram and the L1-resident [`C_LOG2_C_LUT`]
/// (`INV-PR3-SYN5-TM-ENTROPY-FLOOR-3`).
#[inline]
fn hessa_slice_meets_entropy_floor<T: HessaSeqElem>(sub: &[T]) -> bool {
    let mut counts = [0u8; 20];
    let mut canon = 0usize;
    for &elem in sub {
        let idx = elem.code_idx();
        if idx < 20 {
            counts[idx] += 1;
            canon += 1;
        }
    }
    if canon <= 1 {
        return false;
    }
    let lut = &super::super::C_LOG2_C_LUT;
    let mut sum_c_log2_c = 0.0_f32;
    for &cnt in &counts {
        sum_c_log2_c += lut[usize::from(cnt)];
    }
    let canon_f32 = canon as f32;
    let entropy = ((lut[canon] - sum_c_log2_c) / canon_f32).max(0.0);
    entropy >= super::super::developability::SEG_APPLICABILITY_MIN_ENTROPY_BITS
}

/// Evaluates the per-window and interior bilayer-core (`[HESSA_CORE_FLANK..L - HESSA_CORE_FLANK]`)
/// Wootton–Federhen (1993) Shannon entropy applicability floor (`INV-PR3-SYN5-TM-ENTROPY-FLOOR-3`),
/// rejecting pure synthetic homopolymers and tag-fused homopolymers (`PolyC_20`, `PolyC_80`,
/// `PolyL_19`, `PolyL_180`, `His6-TEV-C80`) during whole-sequence TM span scanning while
/// preserving flank-extension monotonicity on genuine multi-residue TM helices.
///
/// Note on synthetic Hessa et al. (2007) reference segments: pure poly-Leu (`L_19`, $H = 0.0\text{ bits}$)
/// is intentionally filtered out by whole-sequence TM scanning under `INV-PR3-SYN5-TM-ENTROPY-FLOOR-3`
/// to prevent homopolymer false positives across proteomic vaults; direct thermodynamic evaluation
/// of an isolated synthetic helix (e.g., `L_19`, $\Delta G_{\text{app}} \approx -7.50\text{ kcal/mol}$)
/// remains available unmodified via [`hessa_segment_dg_kcal`].
#[inline]
fn hessa_window_meets_entropy_floor<T: HessaSeqElem>(win: &[T]) -> bool {
    hessa_slice_meets_entropy_floor(win)
        && hessa_slice_meets_entropy_floor(&win[HESSA_CORE_FLANK..win.len() - HESSA_CORE_FLANK])
}

/// Single-pass canonical Hessa et al. (2007) variable-length (`19..=23`) $\alpha$-TM span engine
/// shared across `count_tm_helices_19*`, `eval_construct_topology_*`, and `append_tm_topology_spans`,
/// guaranteeing 100% bit-exact count and span parity (`INV-BIOPHYS-PARITY`, `INV-RM125-1..3`).
fn visit_hessa_tm_spans_generic<T: HessaSeqElem, F: FnMut(HessaTmSpan)>(
    mature: &[T],
    mut on_span: F,
) {
    let m = mature.len().min(usize::from(u16::MAX));
    if m < HESSA_TM_MIN_LEN {
        return;
    }
    let slice = &mature[..m];
    let mut cum_floor = [0i32; HESSA_RING_LEN];
    let mut cum_core = [0i32; HESSA_RING_LEN];
    let mut filled = 0usize;
    let mut run_floor = 0i32;
    let mut run_core = 0i32;
    let mut island = HessaIslandBuf::new();
    let mut island_max_end = 0usize;
    let mut pending = PendingTmSpans::new();
    let mut has_primary = false;

    for s in 0..=(m - HESSA_TM_MIN_LEN) {
        let max_l = HESSA_TM_MAX_LEN.min(m - s);
        let need_end = s + max_l;
        while filled < need_end {
            let code = slice[filled].code_idx();
            run_floor += i32::from(HESSA_MIN_DG_FLOOR_MCAL[code]);
            run_core += i32::from(HESSA_CORE_EXTRA_MCAL[code]);
            filled += 1;
            cum_floor[filled & HESSA_RING_MASK] = run_floor;
            cum_core[filled & HESSA_RING_MASK] = run_core;
        }
        let base_floor = cum_floor[s & HESSA_RING_MASK];
        let base_core = cum_core[(s + HESSA_CORE_FLANK) & HESSA_RING_MASK];
        let mut best_dg = HESSA_TM_COOP_THRESHOLD_MCAL + 1;
        let mut best_l = 0usize;
        for l in HESSA_TM_MIN_LEN..=max_l {
            let end = s + l;
            let lb = (cum_floor[end & HESSA_RING_MASK] - base_floor)
                + (cum_core[(end - HESSA_CORE_FLANK) & HESSA_RING_MASK] - base_core)
                + HESSA_LEN_CORR_FLOOR_MCAL[l - HESSA_TM_MIN_LEN];
            let max_allowed = best_dg - 1;
            if lb <= max_allowed
                && let Some(dg) = hessa_window_dg_mcal_le_generic(slice, s, l, max_allowed)
                && hessa_window_meets_entropy_floor(&slice[s..end])
            {
                best_dg = dg;
                best_l = l;
            }
        }
        if best_l == 0 {
            continue;
        }
        if !island.is_empty() && s > island_max_end + 1 {
            if has_primary {
                flush_hessa_island(island.as_slice(), &mut on_span);
            } else {
                flush_hessa_island(island.as_slice(), &mut |sp| pending.push(sp));
            }
            island.clear();
        }
        if !has_primary && best_dg <= HESSA_TM_INIT_THRESHOLD_MCAL {
            has_primary = true;
            pending.drain_into(&mut on_span);
        }
        let end = s + best_l - 1;
        if island.is_empty() || end > island_max_end {
            island_max_end = end;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "s < m <= u16::MAX and best_l in 19..=23 fit exactly in u16 and u8"
        )]
        island.push(HessaTmCand {
            start: s as u16,
            len: best_l as u8,
            dg_mcal: best_dg,
        });
    }
    if has_primary {
        flush_hessa_island(island.as_slice(), &mut on_span);
    }
}

/// Visits Hessa et al. (2007) $\alpha$-TM spans on a 5-bit residue code mature slice in a single pass.
pub(super) fn visit_hessa_tm_spans_codes<F: FnMut(HessaTmSpan)>(mature_codes: &[u8], on_span: F) {
    visit_hessa_tm_spans_generic(mature_codes, on_span);
}

/// Visits Hessa et al. (2007) $\alpha$-TM spans directly on an unpacked `&[Residue]` mature slice
/// with zero intermediate copy buffers (`0` stack/heap code copies).
pub(super) fn visit_hessa_tm_spans_residues<F: FnMut(HessaTmSpan)>(mature: &[Residue], on_span: F) {
    visit_hessa_tm_spans_generic(mature, on_span);
}

// ---------------------------------------------------------------------------
// SignalP-HMM + Closed-Form Bayesian SP vs. TM1 Classifier
// ---------------------------------------------------------------------------

/// Internal stack prefix window (`70` aa, matching `SIGNALP_HMM_MAX_PREFIX_LEN`) unpacked by all
/// packed and unpacked signal-peptide entry points to guarantee bit-exact `INV-BIOPHYS-PARITY`
/// across lengths `1..=u16::MAX` while leaving public `SP_UNPACK_WINDOW = 64` unchanged.
const SP_HMM_UNPACK_WINDOW: usize = super::super::signalp_hmm::SIGNALP_HMM_MAX_PREFIX_LEN;
/// Minimum 1-based SPase-I cleavage position (`15..=SP_SCAN_WINDOW`).
const SP_MIN_CLEAVAGE_LEN: usize = 15;
/// Prokaryotic matrix ($N=36$) finite-sample variance offset matching Eukaryotic ($N=161$) scale
/// (used strictly by `signal_peptide_conditional_mle_from_codes` fallback for unlocalized curated SPs).
const SP_PRO_PSSM_OFFSET: i32 = 15;
/// Maximum 0-based start of an N-terminal Hessa TM1 anchor window straddling candidate cleavage.
const SP_TM1_ANCHOR_MAX_START: usize = 20;
/// Minimum residues on each flank of candidate cleavage `c` required for a Hessa window `(s, L)`
/// to count as a cleavage-straddling uncleavable TM1 anchor (`s + 5 <= c && s + L >= c + 5`).
const SP_TM1_CLEAVE_STRADDLE_FLANK: usize = 5;

/// Evaluates whether candidate 1-based cleavage position `c` (`15..=SP_SCAN_WINDOW`) honors the
/// canonical biochemical SPase-I proline exclusion (`P1' != Pro` at `codes[c]`; Barkocy-Gallagher &
/// Bassford 1992, `HA-13`; unsubstantiated `P2 = Pro` hard block retired).
#[inline]
const fn is_spase1_proline_valid(codes: &[u8], c: usize) -> bool {
    c >= SP_MIN_CLEAVAGE_LEN
        && c <= SP_SCAN_WINDOW
        && c + 2 <= codes.len()
        && (codes[c] & 0x1F) != 12
}

/// Rejects synthetic homopolymer / 1-2-letter low-complexity prefixes (`< 3` distinct canonical
/// amino acids in `0..c`, e.g. `"A".repeat(40)`) from de novo SPase-I localization.
#[inline]
fn prefix_has_min_sp_alphabet_diversity(codes: &[u8], c: usize) -> bool {
    let mut mask = 0u32;
    for &raw in &codes[..c.min(codes.len())] {
        let cd = raw & 0x1F;
        if cd < 20 {
            mask |= 1u32 << cd;
        }
    }
    mask.count_ones() >= 3
}

/// Computes the exact SPase-I-valid cleavage probability mass inside `15..=SP_SCAN_WINDOW` and its
/// argmax position directly from `SignalPeptideHmmPosterior::cleavage_cdf_prefix` (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
#[must_use]
fn select_spase1_valid_cleavage_in_window(
    codes: &[u8],
    full_seq_len: usize,
    hmm: &super::super::signalp_hmm::SignalPeptideHmmPosterior,
) -> (f32, Option<u8>) {
    let lim = codes.len().min(SP_HMM_UNPACK_WINDOW);
    let c_hi = SP_SCAN_WINDOW
        .min(full_seq_len.saturating_sub(2))
        .min(lim.saturating_sub(2));
    if c_hi < SP_MIN_CLEAVAGE_LEN {
        return (0.0, None);
    }
    let mut valid_mass = 0.0_f64;
    let mut best_p = 0.0_f32;
    let mut best_c: Option<u8> = None;
    for c in SP_MIN_CLEAVAGE_LEN..=c_hi {
        if !is_spase1_proline_valid(&codes[..lim], c)
            || !prefix_has_min_sp_alphabet_diversity(&codes[..lim], c)
        {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "c <= SP_SCAN_WINDOW == 48 fits in u16"
        )]
        let c_u16 = c as u16;
        let p_c = (hmm.p_cleaved_before(c_u16) - hmm.p_cleaved_before(c_u16 + 1)).max(0.0);
        valid_mass += f64::from(p_c);
        if p_c > best_p {
            best_p = p_c;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "c <= SP_SCAN_WINDOW == 48 fits in u8"
            )]
            {
                best_c = Some(c as u8);
            }
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "valid_mass is a bounded probability sum in [0.0, 1.0]"
    )]
    (valid_mass.clamp(0.0, 1.0) as f32, best_c)
}

/// Scans N-terminal Hessa et al. (2007) windows (`s <= 20`, `L in 19..=23`) for a strictly
/// favorable (`dg_kcal <= 0.0`) uncleavable TM1 anchor that straddles candidate cleavage
/// (`s + 5 <= c && s + L >= c + 5`, or any qualifying window when `map_cleavage_pos` is `None`).
#[must_use]
fn extract_cleavage_straddling_hessa_tm1_dg_kcal(
    codes: &[u8],
    map_cleavage_pos: Option<u16>,
) -> Option<f32> {
    let lim = codes.len().min(SP_HMM_UNPACK_WINDOW);
    if lim < HESSA_TM_MIN_LEN {
        return None;
    }
    let max_s = SP_TM1_ANCHOR_MAX_START.min(lim - HESSA_TM_MIN_LEN);
    let mut best_dg_mcal: Option<i32> = None;
    for s in 0..=max_s {
        for l in HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN {
            let end = s + l;
            if end > lim {
                break;
            }
            if let Some(c) = map_cleavage_pos {
                let c_usize = usize::from(c);
                if s + SP_TM1_CLEAVE_STRADDLE_FLANK > c_usize
                    || end < c_usize + SP_TM1_CLEAVE_STRADDLE_FLANK
                {
                    continue;
                }
            }
            if let Some(dg_mcal) = hessa_window_dg_mcal_le_generic(&codes[..lim], s, l, 0)
                && best_dg_mcal.is_none_or(|prev| dg_mcal < prev)
            {
                best_dg_mcal = Some(dg_mcal);
            }
        }
    }
    best_dg_mcal.map(|mcal| (mcal as f32) / 1000.0)
}

/// Evaluates the 3-state SignalP-HMM + closed-form Bayesian SP-vs-TM1 classifier on a bounded
/// N-terminal 5-bit code prefix (`codes.len() <= SP_HMM_UNPACK_WINDOW = 70`), returning the
/// 1-based cleavage end (`15..=48`) or `None`. Zero heap allocations.
#[must_use]
fn signal_peptide_cleavage_from_codes(codes: &[u8]) -> Option<u8> {
    let lim = codes.len().min(SP_HMM_UNPACK_WINDOW);
    if lim < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let sp = resolve_signal_peptide_posterior_from_codes(
        &codes[..lim],
        codes.len(),
        true,
        SignalPeptideOverride::Predicted,
    )
    .resolved;
    if sp.has_signal_peptide && sp.cleavage_end > 0 {
        u8::try_from(sp.cleavage_end).ok()
    } else {
        None
    }
}

/// Conditional cleavage-site MLE used strictly when an authoritative curated Swiss-Prot
/// `FT SIGNAL` record asserts `has_signal_peptide == true` without an explicit end coordinate
/// (`FT SIGNAL 1..?` or hydrated from a 1-bit Section 6 flag) and thresholded SignalP-HMM returns `None`.
#[must_use]
fn signal_peptide_conditional_mle_from_codes(codes: &[u8]) -> Option<u8> {
    let lim = codes.len().min(SP_HMM_UNPACK_WINDOW);
    if lim < 17 {
        return None;
    }
    let c_hi = SP_SCAN_WINDOW.min(lim - 2);
    let mut best_key: Option<(i32, i32, core::cmp::Reverse<usize>)> = None;
    let mut best_c: Option<u8> = None;

    for c in SP_MIN_CLEAVAGE_LEN..=c_hi {
        // Honor hard SPase-I proline exclusions (P1' != Pro, P2 != Pro)
        if !is_spase1_proline_valid(&codes[..lim], c) {
            continue;
        }
        let mut s_euk = 0i32;
        let mut s_pro = 0i32;
        for j in 0..15 {
            let cd = usize::from(codes[c - 13 + j] & 0x1F);
            s_euk += i32::from(VON_HEIJNE_EUK_PSSM[j][cd]);
            s_pro += i32::from(VON_HEIJNE_PRO_PSSM[j][cd]);
        }
        let pssm = s_euk.max(s_pro - SP_PRO_PSSM_OFFSET);
        let key = (pssm, s_euk, core::cmp::Reverse(c));
        if best_key.is_none_or(|prev| key > prev) {
            best_key = Some(key);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "c <= SP_SCAN_WINDOW == 48 fits in u8"
            )]
            {
                best_c = Some(c as u8);
            }
        }
    }
    best_c
}

fn resolve_sp_decision_from_posteriors(
    prefix: &[u8],
    full_seq_len: usize,
    sp_override: SignalPeptideOverride,
    hmm: &super::super::signalp_hmm::SignalPeptideHmmPosterior,
    posterior: &super::super::bayesian::NTermSpVsTm1Posterior,
) -> ResolvedSignalPeptide {
    use super::super::bayesian::{BayesianDecisionTier, CHOW_CONFIDENT_NEGATIVE_MAX};

    let provenance = sp_override.provenance();
    match sp_override {
        SignalPeptideOverride::Predicted => {
            let (valid_mass, best_valid_c) =
                select_spase1_valid_cleavage_in_window(prefix, full_seq_len, hmm);
            // Single unified Chow (1970) 3-class simplex gate (zero split-threshold divergence):
            // confidently exclude cytosolic background (`p_cytosolic <= 0.20`) AND verify Bayes-
            // optimal SP dominance over TM1 (`p_sp >= 0.50`, `LowCostInfoHint`).
            let cleavage_end = if posterior.sp_tier == BayesianDecisionTier::ConfidentPositive
                && posterior.p_sp.is_finite()
                && posterior.p_sp >= 0.50
                && posterior.p_cytosolic <= CHOW_CONFIDENT_NEGATIVE_MAX
                && valid_mass >= 0.50
            {
                best_valid_c.map_or(0, u16::from)
            } else {
                0
            };
            ResolvedSignalPeptide {
                has_signal_peptide: cleavage_end > 0,
                cleavage_end,
                provenance,
            }
        }
        SignalPeptideOverride::NeuralPredicted { cleavage_end } => match cleavage_end {
            Some(pos) => {
                let max_u16 = u16::try_from(full_seq_len).unwrap_or(u16::MAX);
                let ce = pos.get().min(max_u16);
                ResolvedSignalPeptide {
                    has_signal_peptide: ce > 0,
                    cleavage_end: ce,
                    provenance,
                }
            }
            None => ResolvedSignalPeptide {
                has_signal_peptide: false,
                cleavage_end: 0,
                provenance,
            },
        },
        SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            ..
        } => ResolvedSignalPeptide {
            has_signal_peptide: false,
            cleavage_end: 0,
            provenance,
        },
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: Some(pos),
        } => {
            let max_u16 = u16::try_from(full_seq_len).unwrap_or(u16::MAX);
            ResolvedSignalPeptide {
                has_signal_peptide: true,
                cleavage_end: pos.get().min(max_u16),
                provenance,
            }
        }
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: None,
        } => {
            // Accept HMM cleavage site strictly when the honest 1D physical posterior passes
            // thresholded detection and SPase-I proline exclusion; otherwise fall back to
            // conditional MLE (`composition/tests.rs` all-proline invariant).
            let (valid_mass, best_valid_c) =
                select_spase1_valid_cleavage_in_window(prefix, full_seq_len, hmm);
            let hmm_localized = (posterior.sp_tier == BayesianDecisionTier::ConfidentPositive
                && posterior.p_cytosolic <= CHOW_CONFIDENT_NEGATIVE_MAX
                && valid_mass >= 0.50)
                .then_some(best_valid_c)
                .flatten();
            // Curated Swiss-Prot `FT SIGNAL` is authoritative and is NEVER revoked by prokaryotic
            // lipobox heuristics (`HA-13`).
            let localized = hmm_localized
                .or_else(|| signal_peptide_conditional_mle_from_codes(prefix))
                .map_or(0, u16::from);
            ResolvedSignalPeptide {
                has_signal_peptide: true,
                cleavage_end: localized,
                provenance,
            }
        }
    }
}

/// Bundled signal-peptide decision, raw 3-state SignalP-HMM posterior, and fused Bayesian
/// SP-vs-TM1 posterior returned by [`resolve_signal_peptide_posterior_from_codes`] and
/// [`resolve_signal_peptide_posterior_residues`].
#[derive(Copy, Clone, Debug)]
pub struct SignalPeptidePosteriorBundle {
    pub resolved: ResolvedSignalPeptide,
    pub hmm: super::super::signalp_hmm::SignalPeptideHmmPosterior,
    pub posterior: super::super::bayesian::NTermSpVsTm1Posterior,
}

/// Evaluates signal-peptide status, raw 3-state [`SignalPeptideHmmPosterior`], and fused
/// [`NTermSpVsTm1Posterior`] on a 5-bit residue code prefix (`<= 70` aa) with explicit taxonomic
/// [`LipoboxGuardMode`] gating and zero heap allocation (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[must_use]
pub fn resolve_signal_peptide_posterior_from_codes_with_lipobox_guard(
    codes: &[u8],
    full_seq_len: usize,
    has_intact_n_term: bool,
    sp_override: SignalPeptideOverride,
    lipobox_guard: super::super::signalp_hmm::LipoboxGuardMode,
) -> SignalPeptidePosteriorBundle {
    use super::super::bayesian::{DecisionCostProfile, NTermSpVsTm1Input, fuse_n_term_sp_vs_tm1};
    use super::super::signalp_hmm::{
        SignalPeptideHmmPosterior, evaluate_signal_peptide_hmm_codes_with_lipobox_guard,
    };

    let provenance = sp_override.provenance();
    let empty_hmm = SignalPeptideHmmPosterior {
        p_sp: 0.0,
        p_tm1_anchor: 0.0,
        map_cleavage_pos: None,
        cleavage_cdf_prefix: [0.0; 65],
    };
    if !has_intact_n_term || full_seq_len < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        let posterior = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: empty_hmm,
            hessa_tm1_dg_kcal: None,
            cost_profile: DecisionCostProfile::LowCostInfoHint,
        });
        return SignalPeptidePosteriorBundle {
            resolved: ResolvedSignalPeptide {
                has_signal_peptide: false,
                cleavage_end: 0,
                provenance,
            },
            hmm: empty_hmm,
            posterior,
        };
    }

    let lim = codes.len().min(SP_HMM_UNPACK_WINDOW);
    let prefix = &codes[..lim];
    let hmm = evaluate_signal_peptide_hmm_codes_with_lipobox_guard(
        prefix,
        SequenceTermini::BOTH_INTACT,
        lipobox_guard,
    );
    let hessa_tm1_dg_kcal =
        extract_cleavage_straddling_hessa_tm1_dg_kcal(prefix, hmm.map_cleavage_pos);
    let posterior = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
        hmm,
        hessa_tm1_dg_kcal,
        cost_profile: DecisionCostProfile::LowCostInfoHint,
    });
    let resolved =
        resolve_sp_decision_from_posteriors(prefix, full_seq_len, sp_override, &hmm, &posterior);
    SignalPeptidePosteriorBundle {
        resolved,
        hmm,
        posterior,
    }
}

/// Evaluates signal-peptide status, raw 3-state [`SignalPeptideHmmPosterior`], and fused
/// [`NTermSpVsTm1Posterior`] on a 5-bit residue code prefix (`<= 70` aa) with zero heap allocation
/// under taxonomy-unknown default [`LipoboxGuardMode::default`] (`DisabledUnknownOrEukaryotic`).
#[must_use]
pub fn resolve_signal_peptide_posterior_from_codes(
    codes: &[u8],
    full_seq_len: usize,
    has_intact_n_term: bool,
    sp_override: SignalPeptideOverride,
) -> SignalPeptidePosteriorBundle {
    resolve_signal_peptide_posterior_from_codes_with_lipobox_guard(
        codes,
        full_seq_len,
        has_intact_n_term,
        sp_override,
        super::super::signalp_hmm::LipoboxGuardMode::default(),
    )
}

#[inline]
#[must_use]
fn resolve_signal_peptide_from_codes(
    codes: &[u8],
    full_seq_len: usize,
    has_intact_n_term: bool,
    sp_override: SignalPeptideOverride,
) -> ResolvedSignalPeptide {
    resolve_signal_peptide_posterior_from_codes(codes, full_seq_len, has_intact_n_term, sp_override)
        .resolved
}

/// Evaluates signal-peptide status, raw [`SignalPeptideHmmPosterior`], and fused
/// [`NTermSpVsTm1Posterior`] on `slice` honoring `SequenceTermini`, [`SignalPeptideOverride`], and
/// explicit taxonomic [`LipoboxGuardMode`] (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
pub fn resolve_signal_peptide_posterior_residues_with_lipobox_guard(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
    lipobox_guard: super::super::signalp_hmm::LipoboxGuardMode,
) -> SignalPeptidePosteriorBundle {
    let residues = slice.residues();
    let lim = residues.len().min(SP_HMM_UNPACK_WINDOW);
    let mut codes = [0u8; SP_HMM_UNPACK_WINDOW];
    for (slot, &r) in codes[..lim].iter_mut().zip(residues[..lim].iter()) {
        *slot = r.as_u8() & 0x1F;
    }
    resolve_signal_peptide_posterior_from_codes_with_lipobox_guard(
        &codes[..lim],
        residues.len(),
        slice.termini().has_intact_n_term(),
        sp_override,
        lipobox_guard,
    )
}

/// Evaluates signal-peptide status, raw [`SignalPeptideHmmPosterior`], and fused
/// [`NTermSpVsTm1Posterior`] on `slice` honoring `SequenceTermini` and [`SignalPeptideOverride`]
/// under taxonomy-unknown default [`LipoboxGuardMode::default`] (`DisabledUnknownOrEukaryotic`).
#[inline]
#[must_use]
pub fn resolve_signal_peptide_posterior_residues(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> SignalPeptidePosteriorBundle {
    resolve_signal_peptide_posterior_residues_with_lipobox_guard(
        slice,
        sp_override,
        super::super::signalp_hmm::LipoboxGuardMode::default(),
    )
}

/// Resolves signal peptide status and cleavage end on `slice` honoring `SequenceTermini`,
/// [`SignalPeptideOverride`], and explicit taxonomic [`LipoboxGuardMode`]
/// (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
pub fn resolve_signal_peptide_residues_with_lipobox_guard(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
    lipobox_guard: super::super::signalp_hmm::LipoboxGuardMode,
) -> ResolvedSignalPeptide {
    if let SignalPeptideOverride::NeuralPredicted { cleavage_end } = sp_override {
        let len = slice.residues().len();
        if !slice.termini().has_intact_n_term() || len == 0 {
            return ResolvedSignalPeptide {
                has_signal_peptide: false,
                cleavage_end: 0,
                provenance: SignalPeptideProvenance::Predicted,
            };
        }
        let max_u16 = u16::try_from(len).unwrap_or(u16::MAX);
        let ce = cleavage_end.map_or(0, |p| p.get().min(max_u16));
        return ResolvedSignalPeptide {
            has_signal_peptide: ce > 0,
            cleavage_end: ce,
            provenance: SignalPeptideProvenance::Predicted,
        };
    }
    resolve_signal_peptide_posterior_residues_with_lipobox_guard(slice, sp_override, lipobox_guard)
        .resolved
}

/// Resolves signal peptide status and cleavage end on `slice` honoring both `SequenceTermini`
/// intact-N-terminus gating and [`SignalPeptideOverride`] under taxonomy-unknown default
/// [`LipoboxGuardMode::default`] (`DisabledUnknownOrEukaryotic`).
#[inline]
#[must_use]
pub fn resolve_signal_peptide_residues(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> ResolvedSignalPeptide {
    resolve_signal_peptide_residues_with_lipobox_guard(
        slice,
        sp_override,
        super::super::signalp_hmm::LipoboxGuardMode::default(),
    )
}

/// Unpacks strictly `seq_len.min(SP_HMM_UNPACK_WINDOW)` (`70`) 5-bit residue codes from
/// `packed_seq` into `out`, reading strictly within `packed_5bit_byte_len(seq_len)` bytes (zero
/// over-read on `35 <= seq_len < 70`).
#[inline]
fn unpack_prefix_5bit_codes(
    packed_seq: &[u8],
    seq_len: usize,
    out: &mut [u8; SP_HMM_UNPACK_WINDOW],
) -> usize {
    let n = seq_len.min(SP_HMM_UNPACK_WINDOW);
    let full_blocks = n / 8;
    for (blk, chunk) in packed_seq[..full_blocks * 5]
        .as_chunks::<5>()
        .0
        .iter()
        .enumerate()
    {
        let lo32 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(chunk[4]) << 32);
        let base = blk * 8;
        for k in 0..8 {
            out[base + k] = (w40 & 0x1F) as u8;
            w40 >>= 5;
        }
    }
    let rem = n % 8;
    if rem > 0 {
        let mut w_tail = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        let base = full_blocks * 8;
        for k in 0..rem {
            out[base + k] = (w_tail & 0x1F) as u8;
            w_tail >>= 5;
        }
    }
    n
}

/// Detects a cleavable N-terminal secretory signal peptide within `aa 1..=48` (`slice.len() >= 35`)
/// when `slice.termini().has_intact_n_term()` (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`), returning the
/// 1-based cleavage end offset (`15..=48`, i.e., 0-based start of the mature chain) as `Option<u16>`.
#[inline]
#[must_use]
pub fn signal_peptide_cleavage_pos(slice: crate::types::PolypeptideSlice<'_>) -> Option<u16> {
    if !slice.termini().has_intact_n_term() {
        return None;
    }
    signal_peptide_cleavage_pos_raw(slice.residues())
}

#[inline]
#[must_use]
pub(in crate::biophysics) fn signal_peptide_cleavage_pos_raw(residues: &[Residue]) -> Option<u16> {
    if residues.len() < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let lim = residues.len().min(SP_HMM_UNPACK_WINDOW);
    let mut codes = [0u8; SP_HMM_UNPACK_WINDOW];
    for (slot, &r) in codes[..lim].iter_mut().zip(residues[..lim].iter()) {
        *slot = r.as_u8() & 0x1F;
    }
    signal_peptide_cleavage_from_codes(&codes[..lim]).map(u16::from)
}

/// Detects a cleavable N-terminal secretory signal peptide within `aa 1..=48` (`seq_len >= 35`)
/// directly from a 5-bit packed `.pvpack` sequence slice with zero heap allocations.
#[inline]
#[must_use]
pub fn signal_peptide_cleavage_pos_packed(packed_seq: &[u8], seq_len: usize) -> Option<u16> {
    if seq_len < MIN_SIGNAL_PEPTIDE_SEQ_LEN || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return None;
    }
    let mut codes = [0u8; SP_HMM_UNPACK_WINDOW];
    let n = unpack_prefix_5bit_codes(packed_seq, seq_len, &mut codes);
    signal_peptide_cleavage_from_codes(&codes[..n]).map(u16::from)
}

/// Counts non-overlapping Hessa et al. (2007) $\alpha$-helical transmembrane domains (`L = 19..=23`)
/// across the mature chain of `slice` (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`), excising a cleavable
/// N-terminal signal peptide (`0..sp_end`) **iff** `slice.termini().has_intact_n_term()`.
///
/// Covers Sec61-inserted $\alpha$-helical TM domains only (excludes outer-membrane $\beta$-barrel OMPs).
#[inline]
#[must_use]
pub fn count_tm_helices_19(slice: crate::types::PolypeptideSlice<'_>) -> u8 {
    count_tm_helices_19_with_sp(slice, SignalPeptideOverride::Predicted)
}

/// Returns the 0-based start offset for Hessa et al. (2007) $\alpha$-TM scanning after excising
/// either a resolved `Sec/SPI` signal peptide (`sp.cleavage_end`) or, strictly when
/// `lipobox_guard` is enabled, a prokaryotic `Sec/SPII` lipoprotein presequence (`0..(cys_pos1 - 1)`)
/// on an intact N-terminus (`INV-TRUST-REDOX-LIPOBOX-TIER3-1`, `INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
fn tm_n_term_exclusion_end_codes_with_lipobox_guard(
    prefix_codes: &[u8],
    full_seq_len: usize,
    has_intact_n_term: bool,
    sp: ResolvedSignalPeptide,
    sp_override: SignalPeptideOverride,
    lipobox_guard: super::super::signalp_hmm::LipoboxGuardMode,
) -> usize {
    let sp_end = usize::from(sp.cleavage_end).min(full_seq_len);
    if sp_end > 0
        || !has_intact_n_term
        || matches!(
            sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                ..
            }
        )
    {
        return sp_end;
    }
    super::super::signalp_hmm::detect_prokaryotic_lipobox_cys_pos1_with_guard(
        prefix_codes,
        lipobox_guard,
    )
    .map_or(0, |cys1| cys1.saturating_sub(1).min(full_seq_len))
}

#[inline]
#[must_use]
fn tm_n_term_exclusion_end_codes(
    prefix_codes: &[u8],
    full_seq_len: usize,
    has_intact_n_term: bool,
    sp: ResolvedSignalPeptide,
    sp_override: SignalPeptideOverride,
) -> usize {
    tm_n_term_exclusion_end_codes_with_lipobox_guard(
        prefix_codes,
        full_seq_len,
        has_intact_n_term,
        sp,
        sp_override,
        super::super::signalp_hmm::LipoboxGuardMode::default(),
    )
}

/// Taxonomically gated residue-slice counterpart of
/// [`tm_n_term_exclusion_end_codes_with_lipobox_guard`] (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
pub(in crate::biophysics) fn tm_n_term_exclusion_end_residues_with_lipobox_guard(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_end: u16,
    sp_override: SignalPeptideOverride,
    lipobox_guard: super::super::signalp_hmm::LipoboxGuardMode,
) -> usize {
    let residues = slice.residues();
    let seq_len = residues.len();
    let base = usize::from(sp_end).min(seq_len);
    if base > 0
        || !slice.termini().has_intact_n_term()
        || matches!(
            sp_override,
            SignalPeptideOverride::Curated {
                has_signal_peptide: false,
                ..
            }
        )
    {
        return base;
    }
    super::super::signalp_hmm::detect_prokaryotic_lipobox_cys_pos1_residues_with_guard(
        residues,
        lipobox_guard,
    )
    .map_or(0, |cys1| cys1.saturating_sub(1).min(seq_len))
}

/// Residue-slice counterpart of [`tm_n_term_exclusion_end_codes`] (`INV-TRUST-REDOX-LIPOBOX-TIER3-1`).
#[inline]
#[must_use]
pub(in crate::biophysics) fn tm_n_term_exclusion_end_residues(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_end: u16,
    sp_override: SignalPeptideOverride,
) -> usize {
    tm_n_term_exclusion_end_residues_with_lipobox_guard(
        slice,
        sp_end,
        sp_override,
        super::super::signalp_hmm::LipoboxGuardMode::default(),
    )
}

/// Counts non-overlapping Hessa et al. (2007) $\alpha$-helical transmembrane domains (`L = 19..=23`)
/// on `slice` honoring an explicit [`SignalPeptideOverride`] and taxonomic [`LipoboxGuardMode`]
/// (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
pub fn count_tm_helices_19_with_sp_and_lipobox_guard(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
    lipobox_guard: super::super::signalp_hmm::LipoboxGuardMode,
) -> u8 {
    let residues = slice.residues();
    let sp = resolve_signal_peptide_residues_with_lipobox_guard(slice, sp_override, lipobox_guard);
    let tm_start = tm_n_term_exclusion_end_residues_with_lipobox_guard(
        slice,
        sp.cleavage_end,
        sp_override,
        lipobox_guard,
    );
    count_tm_helices_19_from_slice(&residues[tm_start..])
}

/// Counts non-overlapping Hessa et al. (2007) $\alpha$-helical transmembrane domains (`L = 19..=23`)
/// on `slice` honoring an explicit [`SignalPeptideOverride`].
#[inline]
#[must_use]
pub fn count_tm_helices_19_with_sp(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> u8 {
    count_tm_helices_19_with_sp_and_lipobox_guard(
        slice,
        sp_override,
        super::super::signalp_hmm::LipoboxGuardMode::default(),
    )
}

#[inline]
#[must_use]
pub(in crate::biophysics) fn count_tm_helices_19_from_slice(mature: &[Residue]) -> u8 {
    let mut count = 0u8;
    visit_hessa_tm_spans_residues(mature, |_| {
        count = count.saturating_add(1);
    });
    count
}

#[inline]
#[must_use]
fn count_tm_helices_from_codes(mature_codes: &[u8]) -> u8 {
    let mut count = 0u8;
    visit_hessa_tm_spans_codes(mature_codes, |_| {
        count = count.saturating_add(1);
    });
    count
}

#[inline]
fn with_unpacked_5bit_codes<R, F: FnOnce(&[u8]) -> R>(
    packed_seq: &[u8],
    seq_len: usize,
    f: F,
) -> R {
    const STACK_CAP: usize = 1024;
    if seq_len <= STACK_CAP {
        let mut buf = [0u8; STACK_CAP];
        visit_packed_5bit_codes(packed_seq, seq_len, |pos, code| {
            buf[pos] = code;
        });
        f(&buf[..seq_len])
    } else {
        let mut buf = vec![0u8; seq_len];
        visit_packed_5bit_codes(packed_seq, seq_len, |pos, code| {
            buf[pos] = code;
        });
        f(&buf)
    }
}

/// Cohesive input bundle for 5-bit packed construct-topology evaluators (`C3`), consolidating
/// terminus provenance, SP-hint fast-path gating, and explicit [`SignalPeptideOverride`].
#[derive(Copy, Clone, Debug)]
pub struct PackedTopologyInput<'a> {
    pub packed_seq: &'a [u8],
    pub seq_len: usize,
    pub termini: SequenceTermini,
    pub sp_override: SignalPeptideOverride,
}

impl<'a> PackedTopologyInput<'a> {
    /// Full-length sequence with intact N/C termini and predicted signal peptide evaluation.
    #[inline]
    #[must_use]
    pub const fn full_length(packed_seq: &'a [u8], seq_len: usize) -> Self {
        Self {
            packed_seq,
            seq_len,
            termini: SequenceTermini::BOTH_INTACT,
            sp_override: SignalPeptideOverride::Predicted,
        }
    }

    /// Sequence with explicit [`SequenceTermini`] provenance and predicted signal peptide evaluation.
    #[inline]
    #[must_use]
    pub const fn with_termini(
        packed_seq: &'a [u8],
        seq_len: usize,
        termini: SequenceTermini,
    ) -> Self {
        Self {
            packed_seq,
            seq_len,
            termini,
            sp_override: SignalPeptideOverride::Predicted,
        }
    }

    /// Sequence gated by a precomputed `may_have_sp` hint (e.g. `termini.has_intact_n_term() &&
    /// soa.has_signal_peptide(seq_id)` on non-curated vaults).
    #[inline]
    #[must_use]
    pub const fn with_sp_hint(packed_seq: &'a [u8], seq_len: usize, may_have_sp: bool) -> Self {
        Self {
            packed_seq,
            seq_len,
            termini: if may_have_sp {
                SequenceTermini::BOTH_INTACT
            } else {
                SequenceTermini::NONE
            },
            sp_override: SignalPeptideOverride::Predicted,
        }
    }

    /// Overrides the signal-peptide provenance policy (`Predicted` vs curated `FT SIGNAL`).
    #[inline]
    #[must_use]
    pub const fn with_sp_override(mut self, sp_override: SignalPeptideOverride) -> Self {
        self.sp_override = sp_override;
        self
    }
}

/// Evaluates 5-bit packed Hessa et al. (2007) $\alpha$-TM helix count honoring [`PackedTopologyInput`]
/// (`INV-TERMINUS-BIOPHYS-GATING-2`, `C3`).
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed(input: PackedTopologyInput<'_>) -> u8 {
    if input.seq_len < HESSA_TM_MIN_LEN
        || input.packed_seq.len() < packed_5bit_byte_len(input.seq_len)
    {
        return 0;
    }
    with_unpacked_5bit_codes(input.packed_seq, input.seq_len, |codes| {
        let prefix = &codes[..input.seq_len.min(SP_HMM_UNPACK_WINDOW)];
        let sp = resolve_signal_peptide_from_codes(
            prefix,
            input.seq_len,
            input.termini.has_intact_n_term(),
            input.sp_override,
        );
        let tm_start = tm_n_term_exclusion_end_codes(
            prefix,
            input.seq_len,
            input.termini.has_intact_n_term(),
            sp,
            input.sp_override,
        );
        count_tm_helices_from_codes(&codes[tm_start..])
    })
}

// ---------------------------------------------------------------------------
// MARCOIL-64 MRF-HMM Coiled-Coil & SEG20 Kernels
// ---------------------------------------------------------------------------

/// Counts non-overlapping Delorenzi & Speed (2002) `MARCOIL` 64-state windowless HMM coiled-coil
/// segments across `residues` in $O(L)$ with zero-FN partition-function pre-gating
/// (`INV-CC-MARCOIL-HMM-1`, `INV-CC-MARCOIL-PARITY-4`).
#[inline]
#[must_use]
pub fn count_coiled_coils_28(residues: &[Residue]) -> u8 {
    super::super::coiled_coil_hmm::count_coiled_coil_segments_residues(residues)
}

/// Counts non-overlapping Delorenzi & Speed (2002) `MARCOIL` 64-state windowless HMM coiled-coil
/// segments across the mature chain of `slice` (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`), excising a
/// cleavable N-terminal signal peptide (`0..sp_end`) **iff** `slice.termini().has_intact_n_term()`
/// and honoring an explicit [`SignalPeptideOverride`].
#[inline]
#[must_use]
pub fn count_coiled_coils_28_with_sp(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> u8 {
    let residues = slice.residues();
    let sp = resolve_signal_peptide_residues(slice, sp_override);
    let sp_end = usize::from(sp.cleavage_end).min(residues.len());
    count_coiled_coils_28(&residues[sp_end..])
}

/// Evaluates 5-bit packed mature-chain `MARCOIL` coiled-coil segment count honoring
/// [`PackedTopologyInput`] (`INV-CC-MARCOIL-PARITY-4`, `C3`).
///
/// Pass `PackedTopologyInput::with_termini(packed, len, SequenceTermini::NONE)` to evaluate the
/// raw sequence without N-terminal signal-peptide excision.
#[inline]
#[must_use]
pub fn count_coiled_coils_28_packed(input: PackedTopologyInput<'_>) -> u8 {
    if input.seq_len < super::super::coiled_coil_hmm::COILED_COIL_MIN_SPAN_LEN
        || input.packed_seq.len() < packed_5bit_byte_len(input.seq_len)
    {
        return 0;
    }
    with_unpacked_5bit_codes(input.packed_seq, input.seq_len, |codes| {
        let sp = resolve_signal_peptide_from_codes(
            &codes[..input.seq_len.min(SP_HMM_UNPACK_WINDOW)],
            input.seq_len,
            input.termini.has_intact_n_term(),
            input.sp_override,
        );
        let sp_end = usize::from(sp.cleavage_end).min(input.seq_len);
        super::super::coiled_coil_hmm::count_coiled_coil_segments_codes(&codes[sp_end..])
    })
}

/// Minimum number of canonical residues (`>= 50%` of the 20-aa `SEG` window) required for
/// `SEG-20` complexity evaluation so unknown `X_20` or sparse boundary windows abstain cleanly.
pub(crate) const SEG20_MIN_CANONICAL_RESIDUES: u8 = 10;

/// Per-canonical-residue Kyte-Doolittle tenths ceiling (`< +1.00` mean KD over canonical residues,
/// matching `200` at `n_canon == 20`) preventing hydrophobic homopolymers (`LLLL...`, `L_10 X_10`)
/// from being misclassified as polar `SEG20` low-complexity IDRs across both scalar `longest_idr_seg20`
/// and `topology_spans`.
pub(crate) const SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON: i32 = 10;

/// Exact Q10 low-complexity trigger thresholds `round(n * 1024 * (log2(n) - 2.20))` indexed by
/// canonical residue count `n_canon in 0..=20` inside a 20-residue `SEG` window (`i32::MAX` for
/// `n_canon < 10`, preserving `table[20] == SEG20_LOW_COMPLEXITY_SUM_Q10 == 43_457`).
pub(crate) const SEG20_LOW_COMPLEXITY_THRESHOLD_Q10: [i32; 21] = [
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    i32::MAX,
    11_489,
    14_186,
    17_018,
    19_974,
    23_043,
    26_218,
    29_491,
    32_857,
    36_310,
    39_844,
    SEG20_LOW_COMPLEXITY_SUM_Q10,
];

/// Precomputed `log2(n_canon)` for `n_canon in 0..=20` (`0.0` for `n <= 1`).
pub(crate) const SEG20_LOG2_N: [f32; 21] = [
    0.0,
    0.0,
    1.0,
    1.584_962_5,
    2.0,
    2.321_928,
    2.584_962_5,
    2.807_355,
    3.0,
    3.169_925,
    core::f32::consts::LOG2_10,
    3.459_431_6,
    3.584_962_5,
    3.700_439_7,
    3.807_355,
    3.906_890_6,
    4.0,
    4.087_463,
    4.169_925,
    4.247_927_5,
    4.321_928,
];

/// Precomputed Q10 incremental Shannon entropy deltas `round(1024 * ((c + 1) * log2(c + 1) - c * log2(c)))`
/// for $c \in 0..=20$ inside a 20-residue Wootton-Federhen `SEG` sliding window (`42 bytes`).
pub const SEG20_ENTROPY_DELTA_Q10: [i16; 21] = [
    0, 2048, 2821, 3323, 3696, 3993, 4241, 4453, 4638, 4803, 4950, 5085, 5208, 5322, 5428, 5525,
    5619, 5706, 5788, 5865, 0,
];

#[derive(Copy, Clone)]
struct SegIdrRingState {
    ring: [u8; SEG_IDR_WINDOW],
    counts: [u8; 20],
    ring_pos: usize,
    win_len: u8,
    n_canon: u8,
    seq_pos: usize,
    sum_q10: i32,
    active_span_start: usize,
    active_span_end: usize,
    max_idr_len: u16,
}

/// Shared SSOT predicate checking whether a 20-aa `SEG20` window's canonical counts satisfy
/// both Wootton-Federhen low-complexity ($H \le 2.20\text{ bits}$, `n_canon >= 10`) and
/// non-hydrophobic Kyte-Doolittle exclusion (`mean KD < +1.0`).
#[inline]
#[must_use]
fn seg20_counts_are_non_hydrophobic_low_complexity(
    counts: &[u8; 20],
    sum_q10: i32,
    n_canon: u8,
) -> bool {
    if sum_q10 < SEG20_LOW_COMPLEXITY_THRESHOLD_Q10[usize::from(n_canon)] {
        return false;
    }
    let mut kd_sum = 0i32;
    for (idx, &cnt) in counts.iter().enumerate() {
        kd_sum += i32::from(cnt) * i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
    }
    kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON * i32::from(n_canon)
}

/// Single 20-residue sliding-window sample emitted by [`for_each_seg20_window`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct Seg20WindowSample {
    /// `0`-based inclusive window start index in `residues`.
    pub(crate) win_start: usize,
    /// `0`-based exclusive window end index in `residues` (`win_start + SEG_IDR_WINDOW`).
    pub(crate) win_end: usize,
    /// Incremental Wootton-Federhen Q10 entropy deficit numerator (`sum(c * log2(c)) * 1024`).
    pub(crate) sum_q10: i32,
    /// Exact window Kyte-Doolittle hydropathy sum in tenths (maintained when `TRACK_KD == true`).
    pub(super) kd_sum: i32,
    /// Canonical amino-acid count (`0..=20`) in the current window.
    pub(crate) n_canon: u8,
    counts: [u8; 20],
}

impl Seg20WindowSample {
    /// Returns `true` iff this window is non-hydrophobic (`mean KD < +1.0`) and low-complexity
    /// ($H \le 2.20\text{ bits}$, `n_canon >= 10`), using the tracked `kd_sum` when `TRACK_KD` is
    /// `true` or lazy `counts[0..20]` summation when `TRACK_KD` is `false`.
    #[inline]
    #[must_use]
    pub(super) fn is_non_hydrophobic_low_complexity(&self, tracked_kd: bool) -> bool {
        if tracked_kd {
            self.sum_q10 >= SEG20_LOW_COMPLEXITY_THRESHOLD_Q10[usize::from(self.n_canon)]
                && self.kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON * i32::from(self.n_canon)
        } else {
            seg20_counts_are_non_hydrophobic_low_complexity(
                &self.counts,
                self.sum_q10,
                self.n_canon,
            )
        }
    }

    /// Returns `true` iff this window has `>= SEG20_MIN_CANONICAL_RESIDUES` (`10`) canonical
    /// residues and satisfies the non-hydrophobic Kyte-Doolittle gate (`mean KD < +1.0`).
    #[inline]
    #[must_use]
    pub(super) fn passes_non_hydrophobic_gate(&self) -> bool {
        self.n_canon >= SEG20_MIN_CANONICAL_RESIDUES
            && self.kd_sum < SEG20_MAX_HYDROPHOBIC_KD_TENTHS_PER_CANON * i32::from(self.n_canon)
    }
}

/// Unified zero-allocation 20-residue `SEG20` + Kyte-Doolittle sliding-window driver shared
/// across `longest_idr_seg20_from_slice`, `append_seg_idr_topology_spans`, and
/// `fill_seg20_continuous_scores` (`B3`).
///
/// When `TRACK_KD` is `false`, `kd_sum` is omitted from the per-residue inner loop and evaluated
/// lazily only on low-complexity windows via [`Seg20WindowSample::is_non_hydrophobic_low_complexity`].
#[inline]
pub(crate) fn for_each_seg20_window<const TRACK_KD: bool, F>(
    residues: &[Residue],
    mature_start: usize,
    mut on_window: F,
) where
    F: FnMut(&Seg20WindowSample),
{
    let seq_len = residues.len();
    if seq_len.saturating_sub(mature_start) < SEG_IDR_WINDOW {
        return;
    }
    let mut sample = Seg20WindowSample {
        win_start: mature_start,
        win_end: mature_start + SEG_IDR_WINDOW,
        sum_q10: 0,
        kd_sum: 0,
        n_canon: 0,
        counts: [0u8; 20],
    };
    for &r in &residues[mature_start..mature_start + SEG_IDR_WINDOW] {
        let idx = usize::from(r.as_u8() & 0x1F);
        if TRACK_KD {
            sample.kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        }
        if idx < 20 {
            let c = usize::from(sample.counts[idx]).min(SEG_IDR_WINDOW);
            sample.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c]);
            sample.counts[idx] += 1;
            sample.n_canon += 1;
        }
    }
    on_window(&sample);

    for i in (mature_start + SEG_IDR_WINDOW)..seq_len {
        let out_idx = usize::from(residues[i - SEG_IDR_WINDOW].as_u8() & 0x1F);
        let in_idx = usize::from(residues[i].as_u8() & 0x1F);
        if TRACK_KD {
            sample.kd_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
                - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
        }
        if out_idx != in_idx {
            if out_idx < 20 {
                let c_out = usize::from(sample.counts[out_idx]);
                sample.counts[out_idx] = sample.counts[out_idx].saturating_sub(1);
                sample.sum_q10 -= i32::from(SEG20_ENTROPY_DELTA_Q10[c_out.saturating_sub(1)]);
                sample.n_canon = sample.n_canon.saturating_sub(1);
            }
            if in_idx < 20 {
                let c_in = usize::from(sample.counts[in_idx]).min(SEG_IDR_WINDOW);
                sample.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                sample.counts[in_idx] += 1;
                sample.n_canon += 1;
            }
        }
        sample.win_start = i + 1 - SEG_IDR_WINDOW;
        sample.win_end = i + 1;
        on_window(&sample);
    }
}

impl SegIdrRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0u8; SEG_IDR_WINDOW],
            counts: [0u8; 20],
            ring_pos: 0,
            win_len: 0,
            n_canon: 0,
            seq_pos: 0,
            sum_q10: 0,
            active_span_start: 0,
            active_span_end: 0,
            max_idr_len: 0,
        }
    }

    #[inline]
    fn is_non_hydrophobic_low_complexity(&self) -> bool {
        seg20_counts_are_non_hydrophobic_low_complexity(&self.counts, self.sum_q10, self.n_canon)
    }

    #[inline]
    fn record_low_complexity_window(&mut self) {
        let win_end = self.seq_pos + 1;
        let win_start = win_end - SEG_IDR_WINDOW;
        if self.active_span_end == 0 || win_start > self.active_span_end {
            self.active_span_start = win_start;
        }
        self.active_span_end = win_end;
        let span_len = (self.active_span_end - self.active_span_start).min(usize::from(u16::MAX));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "span_len is clamped to <= u16::MAX"
        )]
        let span_u16 = span_len as u16;
        if span_u16 > self.max_idr_len {
            self.max_idr_len = span_u16;
        }
    }

    #[inline]
    fn step(&mut self, code: u8) {
        let in_idx = usize::from(code & 0x1F);
        if usize::from(self.win_len) < SEG_IDR_WINDOW {
            if in_idx < 20 {
                let c_in = usize::from(self.counts[in_idx]).min(SEG_IDR_WINDOW);
                self.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                self.counts[in_idx] += 1;
                self.n_canon += 1;
            }
            self.ring[self.ring_pos] = code & 0x1F;
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == SEG_IDR_WINDOW {
                self.ring_pos = 0;
                if self.is_non_hydrophobic_low_complexity() {
                    self.record_low_complexity_window();
                }
            }
        } else {
            let out_idx = usize::from(self.ring[self.ring_pos]);
            self.ring[self.ring_pos] = code & 0x1F;
            self.ring_pos += 1;
            if self.ring_pos == SEG_IDR_WINDOW {
                self.ring_pos = 0;
            }
            if out_idx != in_idx {
                if out_idx < 20 {
                    let c_out = usize::from(self.counts[out_idx]);
                    self.counts[out_idx] = self.counts[out_idx].saturating_sub(1);
                    self.sum_q10 -= i32::from(SEG20_ENTROPY_DELTA_Q10[c_out.saturating_sub(1)]);
                    self.n_canon = self.n_canon.saturating_sub(1);
                }
                if in_idx < 20 {
                    let c_in = usize::from(self.counts[in_idx]).min(SEG_IDR_WINDOW);
                    self.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                    self.counts[in_idx] += 1;
                    self.n_canon += 1;
                }
            }
            if self.is_non_hydrophobic_low_complexity() {
                self.record_low_complexity_window();
            }
        }
        self.seq_pos += 1;
    }
}

/// Computes the exact residue length (`0..=65535`) of the longest contiguous Wootton-Federhen `SEG`
/// 20-residue low-complexity / intrinsically disordered region ($H_{20} \le 2.20\text{ bits}$)
/// across the mature chain of `slice` (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`), excising a cleavable
/// N-terminal signal peptide (`0..sp_end`) **iff** `slice.termini().has_intact_n_term()`.
#[inline]
#[must_use]
pub fn longest_idr_seg20(slice: crate::types::PolypeptideSlice<'_>) -> u16 {
    longest_idr_seg20_with_sp(slice, SignalPeptideOverride::Predicted)
}

/// Evaluates `SEG20` longest IDR length on `slice` honoring an explicit [`SignalPeptideOverride`].
#[inline]
#[must_use]
pub fn longest_idr_seg20_with_sp(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> u16 {
    let residues = slice.residues();
    let sp = resolve_signal_peptide_residues(slice, sp_override);
    let start = usize::from(sp.cleavage_end).min(residues.len());
    longest_idr_seg20_from_slice(&residues[start..])
}

#[inline]
#[must_use]
pub(in crate::biophysics) fn longest_idr_seg20_from_slice(mature: &[Residue]) -> u16 {
    if mature.len() < SEG_IDR_WINDOW {
        return 0;
    }
    let mut active_span_start = 0usize;
    let mut active_span_end = 0usize;
    let mut max_idr_len = 0u16;
    for_each_seg20_window::<false, _>(mature, 0, |win| {
        if win.is_non_hydrophobic_low_complexity(false) {
            if active_span_end == 0 || win.win_start > active_span_end {
                active_span_start = win.win_start;
            }
            active_span_end = win.win_end;
            let span_len = (active_span_end - active_span_start).min(usize::from(u16::MAX));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "span_len is clamped to <= u16::MAX"
            )]
            let span_u16 = span_len as u16;
            if span_u16 > max_idr_len {
                max_idr_len = span_u16;
            }
        }
    });
    max_idr_len
}

/// Evaluates 5-bit packed `SEG20` longest IDR length honoring [`PackedTopologyInput`]
/// (`INV-TERMINUS-BIOPHYS-GATING-2`, `C3`).
#[inline]
#[must_use]
pub fn longest_idr_seg20_packed(input: PackedTopologyInput<'_>) -> u16 {
    if input.seq_len < SEG_IDR_WINDOW
        || input.packed_seq.len() < packed_5bit_byte_len(input.seq_len)
    {
        return 0;
    }
    let mut prefix = [0u8; SP_HMM_UNPACK_WINDOW];
    let n = unpack_prefix_5bit_codes(input.packed_seq, input.seq_len, &mut prefix);
    let sp = resolve_signal_peptide_from_codes(
        &prefix[..n],
        input.seq_len,
        input.termini.has_intact_n_term(),
        input.sp_override,
    );
    let sp_end = usize::from(sp.cleavage_end).min(input.seq_len);
    if input.seq_len.saturating_sub(sp_end) < SEG_IDR_WINDOW {
        return 0;
    }
    let mut state = SegIdrRingState::new();
    visit_packed_5bit_codes(input.packed_seq, input.seq_len, |pos, code| {
        if pos >= sp_end {
            state.step(code);
        }
    });
    state.max_idr_len
}

/// Evaluates all four construct-topology sequence properties (`has_signal_peptide`,
/// `signal_peptide_end`, mature-chain `tm_helices`, `coiled_coils`, and `longest_idr`)
/// across `slice` (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`), detecting and excising an N-terminal
/// signal peptide **iff** `slice.termini().has_intact_n_term()`.
#[inline]
#[must_use]
pub fn eval_construct_topology_residues(
    slice: crate::types::PolypeptideSlice<'_>,
) -> ConstructTopologyMetrics {
    eval_construct_topology_residues_with_sp(slice, SignalPeptideOverride::Predicted)
}

/// Evaluates all four construct-topology properties on `slice` honoring an explicit
/// [`SignalPeptideOverride`] (authoritative curated `FT SIGNAL` or predicted von Heijne PSSM).
#[inline]
#[must_use]
pub fn eval_construct_topology_residues_with_sp(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> ConstructTopologyMetrics {
    eval_construct_topology_residues_with_sp_and_tm_hint(slice, sp_override, HessaTmGate::MayHaveTm)
}

/// Evaluates all four construct-topology properties on `slice`, skipping the Hessa TM traversal
/// when `tm_gate == HessaTmGate::ProvenAbsent` (sound zero-FN lower bound from single-pass
/// `scan_composition_hydro_and_tm_gate`, `INV-RM125-4`).
#[inline]
#[must_use]
pub(in crate::biophysics) fn eval_construct_topology_residues_with_sp_and_tm_hint(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
    tm_gate: HessaTmGate,
) -> ConstructTopologyMetrics {
    let residues = slice.residues();
    if residues.len() < super::super::coiled_coil_hmm::COILED_COIL_MIN_SPAN_LEN {
        return ConstructTopologyMetrics::default();
    }
    let sp = resolve_signal_peptide_residues(slice, sp_override);
    let sp_end = usize::from(sp.cleavage_end).min(residues.len());
    let tm_start = tm_n_term_exclusion_end_residues(slice, sp.cleavage_end, sp_override);
    let mature = &residues[sp_end..];
    let tm_helices = match tm_gate {
        HessaTmGate::ProvenAbsent => 0,
        HessaTmGate::MayHaveTm => count_tm_helices_19_from_slice(&residues[tm_start..]),
    };
    let coiled_coils = count_coiled_coils_28(mature);
    let longest_idr = longest_idr_seg20_from_slice(mature);
    ConstructTopologyMetrics {
        has_signal_peptide: sp.has_signal_peptide,
        signal_peptide_end: sp.cleavage_end,
        tm_helices,
        coiled_coils,
        longest_idr,
    }
}

/// Terminus-aware 5-bit packed construct-topology evaluator honoring [`PackedTopologyInput`]
/// (`INV-TERMINUS-BIOPHYS-GATING-2`, `C3`).
#[inline]
#[must_use]
pub fn eval_construct_topology_packed(input: PackedTopologyInput<'_>) -> ConstructTopologyMetrics {
    if input.seq_len < super::super::coiled_coil_hmm::COILED_COIL_MIN_SPAN_LEN
        || input.packed_seq.len() < packed_5bit_byte_len(input.seq_len)
    {
        return ConstructTopologyMetrics::default();
    }
    with_unpacked_5bit_codes(input.packed_seq, input.seq_len, |codes| {
        let prefix = &codes[..input.seq_len.min(SP_HMM_UNPACK_WINDOW)];
        let sp = resolve_signal_peptide_from_codes(
            prefix,
            input.seq_len,
            input.termini.has_intact_n_term(),
            input.sp_override,
        );
        let sp_end = usize::from(sp.cleavage_end).min(input.seq_len);
        let tm_start = tm_n_term_exclusion_end_codes(
            prefix,
            input.seq_len,
            input.termini.has_intact_n_term(),
            sp,
            input.sp_override,
        );
        let tm_helices = count_tm_helices_from_codes(&codes[tm_start..]);
        let coiled_coils =
            super::super::coiled_coil_hmm::count_coiled_coil_segments_codes(&codes[sp_end..]);
        let mut idr_state = SegIdrRingState::new();
        for &code in &codes[sp_end..] {
            idr_state.step(code);
        }
        ConstructTopologyMetrics {
            has_signal_peptide: sp.has_signal_peptide,
            signal_peptide_end: sp.cleavage_end,
            tm_helices,
            coiled_coils,
            longest_idr: idr_state.max_idr_len,
        }
    })
}

#[cfg(test)]
mod commit5_signalp_hmm_tests {
    use super::*;
    use crate::packed::pack_residues_5bit;
    use crate::types::{PolypeptideSlice, SequenceTermini};

    use crate::test_helpers::parse_seq as parse;

    #[test]
    fn signalp_hmm_resolves_canaries_rejects_cytosolic_and_tm1_and_matches_packed_70() {
        let igk =
            parse("METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN");
        let hgh =
            parse("MATGSRTSLLLAFGLLCLPWLQEGSAFPTIPLSRLFDNAMLRAHRLHQLAFDTYQEFEEAYIPKEQKYSFLQNPQ");
        let tem1 =
            parse("MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLC");
        let lysc =
            parse("MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQ");
        for (name, seq, lo, hi) in [
            ("IgK", &igk, 18u16, 23u16),
            ("hGH", &hgh, 24u16, 28u16),
            ("TEM-1", &tem1, 21u16, 25u16),
            ("Lysozyme", &lysc, 16u16, 20u16),
        ] {
            let res = resolve_signal_peptide_residues(
                PolypeptideSlice::full_length(seq),
                SignalPeptideOverride::Predicted,
            );
            assert!(res.has_signal_peptide, "{name} must detect SP: {res:?}");
            assert!(
                (lo..=hi).contains(&res.cleavage_end),
                "{name} cleavage_end={} out of expected [{lo}, {hi}]",
                res.cleavage_end
            );
            let packed = pack_residues_5bit(seq);
            assert_eq!(
                signal_peptide_cleavage_pos(PolypeptideSlice::full_length(seq)),
                signal_peptide_cleavage_pos_packed(&packed, seq.len()),
                "{name} packed/unpacked SP parity mismatch"
            );
        }

        // Cytosolic soluble controls & N-terminal TM1 anchor (CYP3A4) must reject SP
        let gfp =
            parse("MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDH");
        let cah2 =
            parse("MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDK");
        let sod1 =
            parse("MATKAVCVLKGDGPVQGIINFEQKESNGPVKVWGSIKGLTEGLHGFHVHEFGDNTAGCTSAGPHFNPLSRKHGGPK");
        let cyp3a4 =
            parse("MALIPDLAMETWLLLAVSLVLLYLYGTHSHGLFKKLGIPGPTPLPFLGNILSYHKGFCMFDMECHKKYGKVWGFY");
        for (name, seq) in [
            ("GFP", &gfp),
            ("CAH2", &cah2),
            ("SOD1", &sod1),
            ("CYP3A4", &cyp3a4),
        ] {
            let res = resolve_signal_peptide_residues(
                PolypeptideSlice::full_length(seq),
                SignalPeptideOverride::Predicted,
            );
            assert!(
                !res.has_signal_peptide,
                "{name} must NOT classify as cleavable SP: {res:?}"
            );
        }
        assert!(
            count_tm_helices_19(PolypeptideSlice::full_length(&cyp3a4)) >= 1,
            "CYP3A4 N-terminal membrane anchor must classify as TM1"
        );

        // Packed vs unpacked 70-aa parity + single-threshold INV-BIOPHYS-PARITY with
        // `count_tm_helices_19_packed` across boundary lengths 60..=75.
        for len in 60..=igk.len() {
            let sub = &igk[..len];
            let packed = pack_residues_5bit(sub);
            let topo = eval_construct_topology_residues(PolypeptideSlice::full_length(sub));
            assert_eq!(
                topo,
                eval_construct_topology_packed(PackedTopologyInput::with_termini(
                    &packed,
                    len,
                    SequenceTermini::BOTH_INTACT,
                )),
                "packed/unpacked topology parity mismatch at len={len}"
            );
            assert_eq!(
                count_tm_helices_19_packed(PackedTopologyInput::with_sp_hint(
                    &packed,
                    len,
                    topo.has_signal_peptide,
                )),
                topo.tm_helices,
                "INV-BIOPHYS-PARITY mismatch at len={len}"
            );
        }
        for seq in [&igk, &hgh, &tem1, &lysc, &gfp, &cah2, &sod1, &cyp3a4] {
            let packed = pack_residues_5bit(seq);
            let topo = eval_construct_topology_residues(PolypeptideSlice::full_length(seq));
            assert_eq!(
                count_tm_helices_19_packed(PackedTopologyInput::with_sp_hint(
                    &packed,
                    seq.len(),
                    topo.has_signal_peptide,
                )),
                topo.tm_helices,
                "single-threshold SP/TM hint parity must hold for every sequence"
            );
        }
    }

    #[test]
    fn hessa_synthetic_poly_leu_l19_raw_dg_vs_entropy_floor_explicit_contract() {
        // Direct thermodynamic Hessa (2007) Eq. 1+2 Gaussian-weighted evaluation of synthetic
        // L_19 yields the exact strongly inserting positive reference (-7.495 kcal/mol), while
        // whole-sequence TM span scanning explicitly suppresses pure homopolymers under
        // INV-PR3-SYN5-TM-ENTROPY-FLOOR-3.
        let l19 = vec![Residue::L; 19];
        let raw_dg = hessa_segment_dg_kcal(&l19).expect("L_19 raw Hessa dG_app");
        assert!(
            (raw_dg - (-7.495)).abs() < 0.05,
            "L_19 raw Hessa (2007) dG_app must match exact Gaussian-weighted -7.495 kcal/mol, got {raw_dg}"
        );
        let mut scanned = Vec::new();
        visit_hessa_tm_spans_residues(&l19, |sp| scanned.push(sp));
        assert!(
            scanned.is_empty(),
            "whole-sequence Hessa TM scan must explicitly suppress pure homopolymer L_19 (H=0 bits)"
        );
    }

    #[test]
    fn eukaryotic_lipobox_guard_preserves_curated_sp_and_nterm_tm1_with_lipobox_motif() {
        use super::super::super::signalp_hmm::LipoboxGuardMode;

        // Eukaryotic sequence with an N-terminal hydrophobic segment containing `[LVI][ASTVI][GAS]C`
        // (`LAAC`, Cys at 1-based pos 20) followed by soluble mature residues.
        let seq_str =
            "MKKVLLILLLLVLLLLLAACVVLLQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN";
        let res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let slice = PolypeptideSlice::full_length(&res);

        // 1. Curated Swiss-Prot FT SIGNAL without explicit cleavage end MUST NEVER be revoked
        //    to `has_signal_peptide: false` under EITHER LipoboxGuardMode (`HA-13`).
        for mode in [
            LipoboxGuardMode::DisabledUnknownOrEukaryotic,
            LipoboxGuardMode::EnabledProkaryotic,
        ] {
            let curated = resolve_signal_peptide_residues_with_lipobox_guard(
                slice,
                SignalPeptideOverride::Curated {
                    has_signal_peptide: true,
                    cleavage_end: None,
                },
                mode,
            );
            assert!(
                curated.has_signal_peptide,
                "{mode:?} must never revoke a curated Swiss-Prot FT SIGNAL containing [LVI]-x-x-C"
            );
        }

        // 2. Eukaryotic/unknown N-terminal TM1 signal-anchor containing `[LVI][ASTVI][GAS]C`
        //    MUST NOT be excised by prokaryotic lipobox exclusion under default /
        //    DisabledUnknownOrEukaryotic, whereas EnabledProkaryotic excises `0..(cys1 - 1)`.
        let tm1_seq_str =
            "MKKVLLILLLLVLLLLLAACVVLLIILLKKRRQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPK";
        let tm1_res: Vec<Residue> = tm1_seq_str
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let tm1_slice = PolypeptideSlice::full_length(&tm1_res);
        assert_eq!(
            tm_n_term_exclusion_end_residues_with_lipobox_guard(
                tm1_slice,
                0,
                SignalPeptideOverride::Predicted,
                LipoboxGuardMode::DisabledUnknownOrEukaryotic,
            ),
            0,
            "DisabledUnknownOrEukaryotic must not apply prokaryotic lipobox N-terminal excision"
        );
        assert_eq!(
            tm_n_term_exclusion_end_residues(tm1_slice, 0, SignalPeptideOverride::Predicted),
            0,
            "Default taxonomy-unknown wrapper must not apply prokaryotic lipobox excision"
        );
        assert_eq!(
            tm_n_term_exclusion_end_residues_with_lipobox_guard(
                tm1_slice,
                0,
                SignalPeptideOverride::Predicted,
                LipoboxGuardMode::EnabledProkaryotic,
            ),
            19,
            "EnabledProkaryotic must excise 0..(cys1 - 1) on lipobox motif"
        );
        let tm_euk = count_tm_helices_19_with_sp_and_lipobox_guard(
            tm1_slice,
            SignalPeptideOverride::Predicted,
            LipoboxGuardMode::DisabledUnknownOrEukaryotic,
        );
        let tm_default = count_tm_helices_19_with_sp(tm1_slice, SignalPeptideOverride::Predicted);
        let tm_prok = count_tm_helices_19_with_sp_and_lipobox_guard(
            tm1_slice,
            SignalPeptideOverride::Predicted,
            LipoboxGuardMode::EnabledProkaryotic,
        );
        assert!(
            tm_euk >= 1 && tm_default == tm_euk,
            "DisabledUnknownOrEukaryotic / default must retain eukaryotic N-terminal TM1 containing [LVI]-x-x-C, got tm_euk={tm_euk}, tm_default={tm_default}"
        );
        assert_eq!(
            tm_prok, 0,
            "EnabledProkaryotic must continue excising prokaryotic Sec/SPII lipobox presequence from TM1"
        );

        // 3. HA-13: Canonical SPase-I proline exclusion blocks P1' = Pro (`codes[c]`) while
        //    permitting P2 = Pro (`codes[c - 2]`, e.g., `A-P-A | A`).
        let mut codes_p2_pro = vec![Residue::A.as_u8(); 30];
        codes_p2_pro[18] = Residue::P.as_u8(); // P2 for c = 20
        assert!(
            is_spase1_proline_valid(&codes_p2_pro, 20),
            "P2 = Pro (with P1' != Pro) must be permitted by SPase-I proline filter"
        );
        codes_p2_pro[20] = Residue::P.as_u8(); // P1' for c = 20
        assert!(
            !is_spase1_proline_valid(&codes_p2_pro, 20),
            "Canonical P1' = Pro must remain blocked"
        );
    }
}
