//! Construct-topology predictors:
//! - Two-tier N-terminal secretory signal peptide detection: curated `UniProt` Swiss-Prot `FT SIGNAL`
//!   override (`SignalPeptideOverride::Curated`) or canonical von Heijne (1985, 1986) `[-13..+2]`
//!   Euk/Pro Signal Peptidase I PSSM + Bendtsen et al. (2004) D-score / C-score separation with
//!   Hessa (2007) Type-II signal-anchor rejection.
//! - Biological translocon $\alpha$-helical transmembrane insertion free energy $\Delta G_{\text{app}}$
//!   (Hessa et al., 2007 *Nature* 450:1026-1030, $L \in \{19..=23\}$, primary initiation at
//!   $\le 0.00\text{ kcal/mol}$ and Fig. 4 cooperative multi-pass bound $\le +2.00\text{ kcal/mol}$).
//!   Covers Sec61-inserted $\alpha$-helical TM domains only (excludes outer-membrane $\beta$-barrel OMPs).
//! - 28-aa Lupas `COILS` (`MTIDK`) heptads and 20-aa Wootton-Federhen `SEG20` IDR tracts.

use super::super::{KYTE_DOOLITTLE_TENTHS_32, Residue};
use super::terminal::{unpack_tail_w40, visit_packed_5bit_codes};
use super::topology_luts::{
    HESSA_C0, HESSA_COS_100, HESSA_DG_MCAL, HESSA_LEN_CORR_FLOOR_MCAL, HESSA_LEN_CORR_MCAL,
    HESSA_MIN_DG_FLOOR_MCAL, HESSA_SIN_100, HESSA_TM_COOP_THRESHOLD_MCAL,
    HESSA_TM_INIT_THRESHOLD_MCAL, HESSA_TM_MAX_LEN, HESSA_TM_MIN_LEN, VON_HEIJNE_EUK_PSSM,
    VON_HEIJNE_PRO_PSSM,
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

/// Canonical 28-residue (`4 × 7` heptad) sliding window width for Lupas `COILS` (`MTIDK`) coiled-coil detection.
pub const COILED_COIL_WINDOW: usize = 28;

/// Scaled integer log-odds threshold (`240`) over a 28-residue (`4`-heptad) window for classifying
/// a Lupas `COILS` (`MTIDK`) coiled-coil segment.
pub const COILED_COIL_28_THRESHOLD: i16 = 240;

/// Canonical 20-residue sliding window width for Wootton-Federhen `SEG` low-complexity / IDR detection.
pub const SEG_IDR_WINDOW: usize = 20;

/// Minimum `Q10` (`1024 × sum(c_a * log2(c_a))`) threshold (`43,457`, corresponding to
/// $H_{20} \le 2.20\text{ bits}$) for classifying a 20-residue window as low-complexity / intrinsically disordered.
pub const SEG20_LOW_COMPLEXITY_SUM_Q10: i32 = 43_457;

/// Closed 2-variant provenance tag distinguishing curated `UniProt` Swiss-Prot `FT SIGNAL`
/// annotations from de novo von Heijne (1986) PSSM predictions (`size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
            Self::Predicted => SignalPeptideProvenance::Predicted,
            Self::Curated { .. } => SignalPeptideProvenance::Curated,
        }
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
    /// Exact non-overlapping 28-residue Lupas `COILS` (`MTIDK`) coiled-coil segment count (`0..=255`).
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

/// Evaluates exact Hessa et al. (2007) $\Delta G_{\text{app}}(s, L)$ in millicalories/mol for a
/// 5-bit residue code window `codes[start..start + len]` (`len in 19..=23`).
#[inline]
#[must_use]
pub(crate) fn hessa_window_dg_mcal(codes: &[u8], start: usize, len: usize) -> i32 {
    debug_assert!((HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN).contains(&len));
    debug_assert!(start + len <= codes.len());
    let l_idx = len - HESSA_TM_MIN_LEN;
    let table = &HESSA_DG_MCAL[l_idx];
    let win = &codes[start..start + len];
    let mut dg_sum = 0i32;
    let mut dg_sin = 0.0f32;
    let mut dg_cos = 0.0f32;
    for (k, &code) in win.iter().enumerate() {
        let m = table[k][usize::from(code & 0x1F)];
        dg_sum += i32::from(m);
        let mf = f32::from(m);
        dg_sin += mf * HESSA_SIN_100[k];
        dg_cos += mf * HESSA_COS_100[k];
    }
    let mu_mcal_f = HESSA_C0 * dg_sin.hypot(dg_cos);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "mu_mcal_f is non-negative and bounded by ~15,000 mcal, well inside i32"
    )]
    let mu_mcal = mu_mcal_f.round() as i32;
    dg_sum + mu_mcal + HESSA_LEN_CORR_MCAL[l_idx]
}

/// Evaluates exact Hessa et al. (2007) $\Delta G_{\text{app}}$ in kcal/mol for an explicit
/// `19..=23`-residue helix window (returns `None` if `residues.len()` is outside `19..=23`).
#[must_use]
pub fn hessa_segment_dg_kcal(residues: &[Residue]) -> Option<f32> {
    let len = residues.len();
    if !(HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN).contains(&len) {
        return None;
    }
    let mut codes = [0u8; HESSA_TM_MAX_LEN];
    for (slot, &r) in codes[..len].iter_mut().zip(residues.iter()) {
        *slot = r.as_u8() & 0x1F;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "dg_mcal is in [-20_000, +60_000], completely exact in IEEE-754 f32"
    )]
    let kcal = (hessa_window_dg_mcal(&codes[..len], 0, len) as f32) / 1000.0;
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
const HESSA_RING_LEN: usize = HESSA_TM_MAX_LEN + 1;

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

/// Checks whether `mature_codes` contains at least one primary Sec61-initiating transmembrane
/// helix ($\Delta G_{\text{app}} \le \text{HESSA\_TM\_INIT\_THRESHOLD\_MCAL} = 0\text{ kcal/mol}$)
/// using a 24-slot cumulative floor ring (`0` heap allocations, `0` false negatives).
#[inline]
fn has_primary_hessa_tm_helix(mature_codes: &[u8]) -> bool {
    let m = mature_codes.len();
    if m < HESSA_TM_MIN_LEN {
        return false;
    }
    // 24-slot cumulative prefix sum of HESSA_MIN_DG_FLOOR_MCAL (covers L up to 23 cleanly).
    let mut cum = [0i32; HESSA_RING_LEN];
    let mut filled = 0usize;
    let mut running = 0i32;

    for s in 0..=(m - HESSA_TM_MIN_LEN) {
        let max_l = HESSA_TM_MAX_LEN.min(m - s);
        let need_end = s + max_l;
        while filled < need_end {
            running += i32::from(HESSA_MIN_DG_FLOOR_MCAL[usize::from(mature_codes[filled] & 0x1F)]);
            filled += 1;
            cum[filled % HESSA_RING_LEN] = running;
        }
        let base = cum[s % HESSA_RING_LEN];
        for l in HESSA_TM_MIN_LEN..=max_l {
            let lb = (cum[(s + l) % HESSA_RING_LEN] - base)
                + HESSA_LEN_CORR_FLOOR_MCAL[l - HESSA_TM_MIN_LEN];
            if lb <= HESSA_TM_INIT_THRESHOLD_MCAL
                && hessa_window_dg_mcal(mature_codes, s, l) <= HESSA_TM_INIT_THRESHOLD_MCAL
            {
                return true;
            }
        }
    }
    false
}

/// Single canonical Hessa et al. (2007) variable-length (`19..=23`) $\alpha$-TM span engine shared
/// across `count_tm_helices_19*`, `eval_construct_topology_*`, and `append_tm_topology_spans`,
/// guaranteeing 100% bit-exact count and span parity (`INV-BIOPHYS-PARITY`).
pub(super) fn visit_hessa_tm_spans_codes<F: FnMut(HessaTmSpan)>(
    mature_codes: &[u8],
    mut on_span: F,
) {
    let m = mature_codes.len().min(usize::from(u16::MAX));
    if m < HESSA_TM_MIN_LEN || !has_primary_hessa_tm_helix(&mature_codes[..m]) {
        return;
    }
    let mut cum = [0i32; HESSA_RING_LEN];
    let mut filled = 0usize;
    let mut running = 0i32;
    let mut island = HessaIslandBuf::new();
    let mut island_max_end = 0usize;

    for s in 0..=(m - HESSA_TM_MIN_LEN) {
        let max_l = HESSA_TM_MAX_LEN.min(m - s);
        let need_end = s + max_l;
        while filled < need_end {
            running += i32::from(HESSA_MIN_DG_FLOOR_MCAL[usize::from(mature_codes[filled] & 0x1F)]);
            filled += 1;
            cum[filled % HESSA_RING_LEN] = running;
        }
        let base = cum[s % HESSA_RING_LEN];
        let mut best_dg = HESSA_TM_COOP_THRESHOLD_MCAL + 1;
        let mut best_l = 0usize;
        for l in HESSA_TM_MIN_LEN..=max_l {
            let lb = (cum[(s + l) % HESSA_RING_LEN] - base)
                + HESSA_LEN_CORR_FLOOR_MCAL[l - HESSA_TM_MIN_LEN];
            if lb <= HESSA_TM_COOP_THRESHOLD_MCAL {
                let dg = hessa_window_dg_mcal(&mature_codes[..m], s, l);
                if dg <= HESSA_TM_COOP_THRESHOLD_MCAL && dg < best_dg {
                    best_dg = dg;
                    best_l = l;
                }
            }
        }
        if best_l == 0 {
            continue;
        }
        if !island.is_empty() && s > island_max_end + 1 {
            flush_hessa_island(island.as_slice(), &mut on_span);
            island.clear();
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
    flush_hessa_island(island.as_slice(), &mut on_span);
}

/// Visits Hessa et al. (2007) $\alpha$-TM spans on an unpacked `Residue` mature slice using a
/// stack buffer for all sequences `<= 1024` aa (`0` heap allocs on typical chains).
pub(super) fn visit_hessa_tm_spans_residues<F: FnMut(HessaTmSpan)>(mature: &[Residue], on_span: F) {
    const STACK_CODE_CAP: usize = 1024;
    if mature.len() < HESSA_TM_MIN_LEN {
        return;
    }
    if mature.len() <= STACK_CODE_CAP {
        let mut buf = [0u8; STACK_CODE_CAP];
        for (slot, &r) in buf[..mature.len()].iter_mut().zip(mature.iter()) {
            *slot = r.as_u8() & 0x1F;
        }
        visit_hessa_tm_spans_codes(&buf[..mature.len()], on_span);
    } else {
        let mut buf = Vec::with_capacity(mature.len());
        buf.extend(mature.iter().map(|r| r.as_u8() & 0x1F));
        visit_hessa_tm_spans_codes(&buf, on_span);
    }
}

// ---------------------------------------------------------------------------
// von Heijne (1985, 1986) + Bendtsen (2004) Signal Peptide Classifier
// ---------------------------------------------------------------------------

/// Minimum Bendtsen (2004) combined D-score (`S_pssm + S_h + S_n`) for de novo Sec/SPI detection.
const SP_D_SCORE_THRESHOLD: i32 = 74;
/// Minimum von Heijne (1986) cleavage-site PSSM log-odds score (`10 * ln`) for a valid candidate.
const SP_PSSM_MIN_SCORE: i32 = 16;
/// Prokaryotic matrix ($N=36$) finite-sample variance offset matching Eukaryotic ($N=161$) scale.
const SP_PRO_PSSM_OFFSET: i32 = 15;
/// Minimum 8-aa unbroken hydrophobic core Kyte-Doolittle tenths sum (`136` = mean `1.70`).
const SP_H_CORE_MIN_KD_TENTHS: i32 = 136;
/// Maximum Hessa $\Delta G_{\text{app}}$ (mcal/mol) classifying an N-terminal helix continuing
/// $\ge c + 5$ into the mature chain as an uncleaved Type-II transmembrane signal anchor.
const SP_SIGNAL_ANCHOR_DG_MCAL: i32 = -500;
/// Maximum 0-based start of the 8-aa hydrophobic core (`n`-region length `1..=18`).
const SP_H_START_MAX: usize = 18;
/// Minimum S1 (`-1`) log-odds weight (`-10`) excluding hydrophobic outliers (`Leu = -24`) and
/// forbidden residues (`-40`) while retaining all small/polar observed S1 residues (`A,G,S,C,T,Q,P`).
const SP_S1_MIN_WEIGHT: i8 = -10;

#[inline]
const fn is_sp_charged_or_pro_code(code: u8) -> bool {
    matches!(
        code,
        2 | 3 | 8 | 12 | 14 // D, E, K, P, R
    )
}

#[inline]
const fn is_sp_c_region_polar_or_turn_code(code: u8) -> bool {
    matches!(
        code,
        2 | 3 | 5 | 6 | 8 | 11 | 12 | 13 | 14 | 15 | 16 | 19 // D, E, G, H, K, N, P, Q, R, S, T, Y
    )
}

#[inline]
fn eval_von_heijne_pssm_at(codes: &[u8], c: usize) -> Option<(i32, i32)> {
    // Hard Signal Peptidase I proline exclusions at P1' (idx c) and P2 (idx c - 2)
    if codes[c] == 12 || codes[c - 2] == 12 {
        return None;
    }
    let m1_code = usize::from(codes[c - 1] & 0x1F);
    let m3_code = usize::from(codes[c - 3] & 0x1F);
    let euk_ok = VON_HEIJNE_EUK_PSSM[12][m1_code] >= SP_S1_MIN_WEIGHT
        && VON_HEIJNE_EUK_PSSM[10][m3_code] > -40;
    let pro_ok = VON_HEIJNE_PRO_PSSM[12][m1_code] >= SP_S1_MIN_WEIGHT
        && VON_HEIJNE_PRO_PSSM[10][m3_code] > -40;
    if !euk_ok && !pro_ok {
        return None;
    }
    let mut s_euk = 0i32;
    let mut s_pro = 0i32;
    for j in 0..15 {
        let cd = usize::from(codes[c - 13 + j] & 0x1F);
        s_euk += i32::from(VON_HEIJNE_EUK_PSSM[j][cd]);
        s_pro += i32::from(VON_HEIJNE_PRO_PSSM[j][cd]);
    }
    let pssm = match (euk_ok, pro_ok) {
        (true, true) => s_euk.max(s_pro - SP_PRO_PSSM_OFFSET),
        (true, false) => s_euk,
        (false, true) => s_pro - SP_PRO_PSSM_OFFSET,
        (false, false) => return None,
    };
    Some((pssm, s_euk))
}

#[inline]
fn is_hessa_type2_signal_anchor(codes: &[u8], h_start: usize, cleave_pos: usize) -> bool {
    let lim = codes.len();
    if lim < HESSA_TM_MIN_LEN {
        return false;
    }
    let s_lo = h_start.saturating_sub(2);
    let s_hi = (h_start + 4).min(lim - HESSA_TM_MIN_LEN);
    for s in s_lo..=s_hi {
        for l in [19usize, 21, 23] {
            if s + l <= lim
                && s + l >= cleave_pos + 5
                && hessa_window_dg_mcal(codes, s, l) <= SP_SIGNAL_ANCHOR_DG_MCAL
            {
                return true;
            }
        }
    }
    false
}

/// Evaluates canonical von Heijne (1985, 1986) `[-13..+2]` Euk/Pro PSSM + Bendtsen (2004)
/// D-score detection / C-score cleavage localization + Hessa (2007) Type-II signal-anchor
/// rejection on a bounded N-terminal 5-bit code prefix (`codes.len() <= SP_UNPACK_WINDOW = 64`).
///
/// Requires `codes.len() >= MIN_SIGNAL_PEPTIDE_SEQ_LEN` (`35`). Returns 1-based cleavage end
/// (`15..=48`) or `None`. Zero heap allocations.
#[must_use]
fn signal_peptide_cleavage_from_codes(codes: &[u8]) -> Option<u8> {
    let lim = codes.len().min(SP_UNPACK_WINDOW);
    if lim < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let c_hi = SP_SCAN_WINDOW.min(lim - 2);

    let mut pref_kd = [0i32; SP_UNPACK_WINDOW + 1];
    let mut pref_bad_h = [0u8; SP_UNPACK_WINDOW + 1];
    let mut pref_bas = [0u8; SP_UNPACK_WINDOW + 1];
    let mut pref_aci = [0u8; SP_UNPACK_WINDOW + 1];
    for (i, &raw) in codes[..lim].iter().enumerate() {
        let cd = raw & 0x1F;
        pref_kd[i + 1] = pref_kd[i] + i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(cd)]);
        pref_bad_h[i + 1] = pref_bad_h[i] + u8::from(is_sp_charged_or_pro_code(cd) || cd >= 20);
        pref_bas[i + 1] = pref_bas[i] + u8::from(matches!(cd, 8 | 14));
        pref_aci[i + 1] = pref_aci[i] + u8::from(matches!(cd, 2 | 3));
    }

    let mut best_d = i32::MIN;
    let mut best_loc: Option<(i32, i32, i32, core::cmp::Reverse<usize>)> = None;
    let mut best_c: Option<u8> = None;

    for c in 15..=c_hi {
        let Some((pssm, s_euk)) = eval_von_heijne_pssm_at(&codes[..lim], c) else {
            continue;
        };
        if pssm < SP_PSSM_MIN_SCORE {
            continue;
        }
        // von Heijne (1985) polar/turn c-region requirement in [c - 6 ..= c]
        if !codes[c.saturating_sub(6)..=c]
            .iter()
            .any(|&cd| is_sp_c_region_polar_or_turn_code(cd & 0x1F))
        {
            continue;
        }
        let h_lo = c.saturating_sub(20).max(1);
        let h_hi = SP_H_START_MAX.min(c.saturating_sub(10));
        let mut best_h_kd = i32::MIN;
        let mut best_h_start: Option<usize> = None;
        let mut best_n_net = 0i32;
        for h_start in h_lo..=h_hi {
            let bas = pref_bas[h_start];
            let aci = pref_aci[h_start];
            let net = i32::from(bas) - i32::from(aci);
            // von Heijne (1985) J. Mol. Biol. 184:99: eukaryotic n-regions tolerate a single
            // acidic residue (e.g. ME.../MD..., net >= -1), whereas acidic-rich (aci > 1) or
            // strongly anionic (net < -1) N-termini are cytosolic/non-secretory.
            if aci > 1 || net < -1 {
                continue;
            }
            if pref_bad_h[h_start + 8] == pref_bad_h[h_start] {
                let kd8 = pref_kd[h_start + 8] - pref_kd[h_start];
                if kd8 > best_h_kd {
                    best_h_kd = kd8;
                    best_h_start = Some(h_start);
                    best_n_net = net;
                }
            }
        }
        let Some(h_start) = best_h_start.filter(|_| best_h_kd >= SP_H_CORE_MIN_KD_TENTHS) else {
            continue;
        };
        if is_hessa_type2_signal_anchor(&codes[..lim], h_start, c) {
            continue;
        }
        let n_bonus = if best_n_net >= 1 {
            12 + (best_n_net - 1).min(2) * 3
        } else if best_n_net == 0 {
            -10
        } else {
            -12
        };
        let d_score = pssm + (best_h_kd - SP_H_CORE_MIN_KD_TENTHS) / 2 + n_bonus;
        if d_score > best_d {
            best_d = d_score;
        }
        let loc_key = (pssm, d_score, s_euk, core::cmp::Reverse(c));
        if best_loc.is_none_or(|prev| loc_key > prev) {
            best_loc = Some(loc_key);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "c <= SP_SCAN_WINDOW == 48 fits in u8"
            )]
            {
                best_c = Some(c as u8);
            }
        }
    }

    if best_d >= SP_D_SCORE_THRESHOLD {
        best_c
    } else {
        None
    }
}

/// Conditional cleavage-site MLE used strictly when an authoritative curated Swiss-Prot
/// `FT SIGNAL` record asserts `has_signal_peptide == true` without an explicit end coordinate
/// (`FT SIGNAL 1..?` or hydrated from a 1-bit Section 6 flag) and thresholded von Heijne returns `None`.
#[must_use]
fn signal_peptide_conditional_mle_from_codes(codes: &[u8]) -> Option<u8> {
    let lim = codes.len().min(SP_UNPACK_WINDOW);
    if lim < 17 {
        return None;
    }
    let c_hi = SP_SCAN_WINDOW.min(lim - 2);
    let mut best_key: Option<(i32, i32, core::cmp::Reverse<usize>)> = None;
    let mut best_c: Option<u8> = None;

    for c in 15..=c_hi {
        // Honor hard SPase-I proline exclusions (P1' != Pro, P2 != Pro)
        if codes[c] == 12 || codes[c - 2] == 12 {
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

#[inline]
#[must_use]
fn resolve_signal_peptide_from_codes(
    codes: &[u8],
    full_seq_len: usize,
    has_intact_n_term: bool,
    sp_override: SignalPeptideOverride,
) -> ResolvedSignalPeptide {
    let provenance = sp_override.provenance();
    if !has_intact_n_term || full_seq_len < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return ResolvedSignalPeptide {
            has_signal_peptide: false,
            cleavage_end: 0,
            provenance,
        };
    }
    match sp_override {
        SignalPeptideOverride::Predicted => {
            let cleavage_end = signal_peptide_cleavage_from_codes(codes).map_or(0, u16::from);
            ResolvedSignalPeptide {
                has_signal_peptide: cleavage_end > 0,
                cleavage_end,
                provenance,
            }
        }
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
            let localized = signal_peptide_cleavage_from_codes(codes)
                .or_else(|| signal_peptide_conditional_mle_from_codes(codes))
                .map_or(0, u16::from);
            ResolvedSignalPeptide {
                has_signal_peptide: true,
                cleavage_end: localized,
                provenance,
            }
        }
    }
}

/// Resolves signal peptide status and cleavage end on `slice` honoring both `SequenceTermini`
/// intact-N-terminus gating and [`SignalPeptideOverride`].
#[inline]
#[must_use]
pub fn resolve_signal_peptide_residues(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> ResolvedSignalPeptide {
    let residues = slice.residues();
    let lim = residues.len().min(SP_UNPACK_WINDOW);
    let mut codes = [0u8; SP_UNPACK_WINDOW];
    for (slot, &r) in codes[..lim].iter_mut().zip(residues[..lim].iter()) {
        *slot = r.as_u8() & 0x1F;
    }
    resolve_signal_peptide_from_codes(
        &codes[..lim],
        residues.len(),
        slice.termini().has_intact_n_term(),
        sp_override,
    )
}

/// Unpacks strictly `seq_len.min(SP_UNPACK_WINDOW)` 5-bit residue codes from `packed_seq` into
/// `out`, reading strictly within `packed_5bit_byte_len(seq_len)` bytes (zero over-read on
/// `35 <= seq_len < 64`).
#[inline]
fn unpack_prefix_5bit_codes(
    packed_seq: &[u8],
    seq_len: usize,
    out: &mut [u8; SP_UNPACK_WINDOW],
) -> usize {
    let n = seq_len.min(SP_UNPACK_WINDOW);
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
    let lim = residues.len().min(SP_UNPACK_WINDOW);
    let mut codes = [0u8; SP_UNPACK_WINDOW];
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
    let mut codes = [0u8; SP_UNPACK_WINDOW];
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

/// Counts non-overlapping Hessa et al. (2007) $\alpha$-helical transmembrane domains (`L = 19..=23`)
/// on `slice` honoring an explicit [`SignalPeptideOverride`].
#[inline]
#[must_use]
pub fn count_tm_helices_19_with_sp(
    slice: crate::types::PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> u8 {
    let residues = slice.residues();
    let sp = resolve_signal_peptide_residues(slice, sp_override);
    let start = usize::from(sp.cleavage_end).min(residues.len());
    count_tm_helices_19_from_slice(&residues[start..])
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

/// Terminus-aware 5-bit packed Hessa et al. (2007) $\alpha$-TM helix counter (`INV-TERMINUS-BIOPHYS-GATING-2`):
/// runs von Heijne `signal_peptide_cleavage_pos_packed` **iff** `termini.has_intact_n_term()`.
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed_with_termini(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
) -> u8 {
    count_tm_helices_19_packed_with_sp_override(
        packed_seq,
        seq_len,
        termini,
        SignalPeptideOverride::Predicted,
    )
}

/// Evaluates 5-bit packed Hessa et al. (2007) $\alpha$-TM helix count honoring an explicit
/// [`SignalPeptideOverride`] (used by Sentinel Pass 3A on curated Swiss-Prot vaults).
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed_with_sp_override(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
    sp_override: SignalPeptideOverride,
) -> u8 {
    if seq_len < HESSA_TM_MIN_LEN || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    with_unpacked_5bit_codes(packed_seq, seq_len, |codes| {
        let sp = resolve_signal_peptide_from_codes(
            &codes[..seq_len.min(SP_UNPACK_WINDOW)],
            seq_len,
            termini.has_intact_n_term(),
            sp_override,
        );
        let sp_end = usize::from(sp.cleavage_end).min(seq_len);
        count_tm_helices_from_codes(&codes[sp_end..])
    })
}

/// Evaluates 5-bit packed Hessa et al. (2007) $\alpha$-TM helix count, running
/// `signal_peptide_cleavage_pos_packed` only when `may_have_sp` is `true`
/// (e.g. `termini.has_intact_n_term() && soa.has_signal_peptide(seq_id)` on non-curated vaults).
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed_with_sp_hint(
    packed_seq: &[u8],
    seq_len: usize,
    may_have_sp: bool,
) -> u8 {
    let termini = if may_have_sp {
        SequenceTermini::BOTH_INTACT
    } else {
        SequenceTermini::NONE
    };
    count_tm_helices_19_packed_with_sp_override(
        packed_seq,
        seq_len,
        termini,
        SignalPeptideOverride::Predicted,
    )
}

// ---------------------------------------------------------------------------
// Lupas COILS (MTIDK) 28-aa Coiled-Coil & Wootton-Federhen SEG20 IDR Kernels
// ---------------------------------------------------------------------------

/// Scaled Lupas, Van Dyke & Stock (1991) / Lupas (1996) `2.5x` core-weighted `COILS` (`MTIDK`)
/// heptad repeat log-odds matrix (`[a, b, c, d, e, f, g, 0]` per residue `0..32`, `256 bytes` = `4` cache lines,
/// `INV-CC-LUPAS96-CORE-BALANCE-1`).
pub const LUPAS_MTIDK_LOG_ODDS_32: [[i8; 8]; 32] = [
    [-4, 6, 5, -2, 3, 6, 3, 0],             // A (0)
    [-4, -12, -12, -4, -12, -12, -12, 0],   // C (1)
    [-56, 7, 7, -56, 4, 7, 5, 0],           // D (2)
    [-48, 10, 10, -48, 13, 9, 11, 0],       // E (3)
    [6, -14, -14, 8, -14, -14, -14, 0],     // F (4)
    [-56, -24, -24, -56, -24, -20, -24, 0], // G (5)
    [-16, 3, 3, -16, 3, 3, 3, 0],           // H (6)
    [32, -10, -12, 28, -10, -12, -10, 0],   // I (7)
    [-42, 9, 9, -46, 12, 9, 11, 0],         // K (8)
    [35, -6, -8, 42, -8, -8, -8, 0],        // L (9)
    [22, -4, -6, 24, -4, -6, -6, 0],        // M (10)
    [4, 5, 5, -20, 4, 6, 4, 0],             // N (11)
    [-64, -40, -40, -64, -40, -40, -40, 0], // P (12)
    [-28, 8, 8, -24, 11, 8, 10, 0],         // Q (13)
    [-42, 8, 8, -46, 11, 8, 11, 0],         // R (14)
    [-32, 3, 4, -32, 2, 4, 2, 0],           // S (15)
    [-24, 2, 2, -24, 2, 3, 2, 0],           // T (16)
    [22, -8, -10, 18, -10, -10, -10, 0],    // V (17)
    [-10, -16, -16, -8, -16, -16, -16, 0],  // W (18)
    [10, -12, -12, 12, -12, -10, -12, 0],   // Y (19)
    [-16, -16, -16, -16, -16, -16, -16, 0], // B (20)
    [-16, -16, -16, -16, -16, -16, -16, 0], // Z (21)
    [-16, -16, -16, -16, -16, -16, -16, 0], // J (22)
    [-16, -16, -16, -16, -16, -16, -16, 0], // U (23)
    [-16, -16, -16, -16, -16, -16, -16, 0], // O (24)
    [-16, -16, -16, -16, -16, -16, -16, 0], // X (25)
    [-16, -16, -16, -16, -16, -16, -16, 0], // 26
    [-16, -16, -16, -16, -16, -16, -16, 0], // 27
    [-16, -16, -16, -16, -16, -16, -16, 0], // 28
    [-16, -16, -16, -16, -16, -16, -16, 0], // 29
    [-16, -16, -16, -16, -16, -16, -16, 0], // 30
    [-16, -16, -16, -16, -16, -16, -16, 0], // 31
];

/// Pre-rotated 7-phase lookup table `LUPAS_MTIDK_PHASE_LUT[code][pos_mod7][phase]` (`1,792 bytes`),
/// exploiting $28 \equiv 0 \pmod 7$ so both entering (`i`) and leaving (`i - 28`) residues share
/// `pos_mod7 = i % 7` and update all 7 heptad phases with zero runtime modulo arithmetic.
pub(super) const LUPAS_MTIDK_PHASE_LUT: [[[i8; 8]; 7]; 32] = {
    let mut table = [[[0i8; 8]; 7]; 32];
    let mut c = 0usize;
    while c < 32 {
        let base = LUPAS_MTIDK_LOG_ODDS_32[c];
        let mut r = 0usize;
        while r < 7 {
            let mut f = 0usize;
            while f < 7 {
                let reg = if r + f >= 7 { r + f - 7 } else { r + f };
                table[c][r][f] = base[reg];
                f += 1;
            }
            r += 1;
        }
        c += 1;
    }
    table
};

#[derive(Copy, Clone)]
struct CoiledCoilRingState {
    ring: [u8; COILED_COIL_WINDOW],
    ring_pos: usize,
    pos_mod7: usize,
    win_len: u8,
    seq_pos: usize,
    last_end_pos: usize,
    phase_sum: [i16; 7],
    count: u8,
}

impl CoiledCoilRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0u8; COILED_COIL_WINDOW],
            ring_pos: 0,
            pos_mod7: 0,
            win_len: 0,
            seq_pos: 0,
            last_end_pos: 0,
            phase_sum: [0i16; 7],
            count: 0,
        }
    }

    #[inline]
    const fn has_active_heptad(&self) -> bool {
        self.phase_sum[0] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[1] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[2] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[3] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[4] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[5] >= COILED_COIL_28_THRESHOLD
            || self.phase_sum[6] >= COILED_COIL_28_THRESHOLD
    }

    #[inline]
    fn record_coiled_coil_window(&mut self) {
        let win_end = self.seq_pos + 1;
        let win_start = win_end + 1 - COILED_COIL_WINDOW;
        if self.last_end_pos == 0 || win_start > self.last_end_pos + 1 {
            self.count = self.count.saturating_add(1);
        }
        self.last_end_pos = win_end;
    }

    #[inline]
    fn step(&mut self, code: u8) {
        let in_idx = usize::from(code & 0x1F);
        let r = self.pos_mod7;
        self.pos_mod7 = if r == 6 { 0 } else { r + 1 };
        let in_rot = &LUPAS_MTIDK_PHASE_LUT[in_idx][r];

        if usize::from(self.win_len) < COILED_COIL_WINDOW {
            self.ring[self.ring_pos] = code & 0x1F;
            for (sum_slot, &in_v) in self.phase_sum.iter_mut().zip(in_rot.iter()) {
                *sum_slot += i16::from(in_v);
            }
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == COILED_COIL_WINDOW {
                self.ring_pos = 0;
                if self.has_active_heptad() {
                    self.record_coiled_coil_window();
                }
            }
        } else {
            let out_idx = usize::from(self.ring[self.ring_pos]);
            let out_rot = &LUPAS_MTIDK_PHASE_LUT[out_idx][r];
            self.ring[self.ring_pos] = code & 0x1F;
            for ((sum_slot, &in_v), &out_v) in self
                .phase_sum
                .iter_mut()
                .zip(in_rot.iter())
                .zip(out_rot.iter())
            {
                *sum_slot += i16::from(in_v) - i16::from(out_v);
            }
            self.ring_pos += 1;
            if self.ring_pos == COILED_COIL_WINDOW {
                self.ring_pos = 0;
            }
            if self.has_active_heptad() {
                self.record_coiled_coil_window();
            }
        }
        self.seq_pos += 1;
    }
}

/// Counts greedy non-overlapping 28-residue (`4`-heptad) Lupas `COILS` (`MTIDK`) coiled-coil
/// segments across `residues` in $O(L)$ with zero heap allocations and zero floating-point ops
/// (`INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[inline]
#[must_use]
pub fn count_coiled_coils_28(residues: &[Residue]) -> u8 {
    if residues.len() < COILED_COIL_WINDOW {
        return 0;
    }
    let mut state = CoiledCoilRingState::new();
    for &r in residues {
        state.step(r.as_u8());
    }
    state.count
}

/// Counts greedy non-overlapping 28-residue (`4`-heptad) Lupas `COILS` (`MTIDK`) coiled-coil
/// segments directly from a 5-bit packed `.pvpack` sequence slice in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn count_coiled_coils_28_packed(packed_seq: &[u8], seq_len: usize) -> u8 {
    if seq_len < COILED_COIL_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let mut state = CoiledCoilRingState::new();
    visit_packed_5bit_codes(packed_seq, seq_len, |_, code| {
        state.step(code);
    });
    state.count
}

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
    seq_pos: usize,
    sum_q10: i32,
    active_span_start: usize,
    active_span_end: usize,
    max_idr_len: u16,
}

impl SegIdrRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0u8; SEG_IDR_WINDOW],
            counts: [0u8; 20],
            ring_pos: 0,
            win_len: 0,
            seq_pos: 0,
            sum_q10: 0,
            active_span_start: 0,
            active_span_end: 0,
            max_idr_len: 0,
        }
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
            }
            self.ring[self.ring_pos] = code & 0x1F;
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == SEG_IDR_WINDOW {
                self.ring_pos = 0;
                if self.sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 {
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
                }
                if in_idx < 20 {
                    let c_in = usize::from(self.counts[in_idx]).min(SEG_IDR_WINDOW);
                    self.sum_q10 += i32::from(SEG20_ENTROPY_DELTA_Q10[c_in]);
                    self.counts[in_idx] += 1;
                }
            }
            if self.sum_q10 >= SEG20_LOW_COMPLEXITY_SUM_Q10 {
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
    let mut state = SegIdrRingState::new();
    for &r in mature {
        state.step(r.as_u8());
    }
    state.max_idr_len
}

/// Terminus-aware 5-bit packed `SEG20` longest IDR evaluator (`INV-TERMINUS-BIOPHYS-GATING-2`):
/// runs von Heijne `signal_peptide_cleavage_pos_packed` **iff** `termini.has_intact_n_term()`.
#[inline]
#[must_use]
pub fn longest_idr_seg20_packed_with_termini(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
) -> u16 {
    longest_idr_seg20_packed_with_sp_override(
        packed_seq,
        seq_len,
        termini,
        SignalPeptideOverride::Predicted,
    )
}

/// Evaluates 5-bit packed `SEG20` longest IDR length honoring an explicit [`SignalPeptideOverride`]
/// (used by Sentinel Pass 3A on curated Swiss-Prot vaults).
#[inline]
#[must_use]
pub fn longest_idr_seg20_packed_with_sp_override(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
    sp_override: SignalPeptideOverride,
) -> u16 {
    if seq_len < SEG_IDR_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let mut prefix = [0u8; SP_UNPACK_WINDOW];
    let n = unpack_prefix_5bit_codes(packed_seq, seq_len, &mut prefix);
    let sp = resolve_signal_peptide_from_codes(
        &prefix[..n],
        seq_len,
        termini.has_intact_n_term(),
        sp_override,
    );
    let sp_end = usize::from(sp.cleavage_end).min(seq_len);
    if seq_len.saturating_sub(sp_end) < SEG_IDR_WINDOW {
        return 0;
    }
    let mut state = SegIdrRingState::new();
    visit_packed_5bit_codes(packed_seq, seq_len, |pos, code| {
        if pos >= sp_end {
            state.step(code);
        }
    });
    state.max_idr_len
}

/// Evaluates 5-bit packed `SEG20` longest IDR length, running `signal_peptide_cleavage_pos_packed`
/// only when `may_have_sp` is `true`.
#[inline]
#[must_use]
pub fn longest_idr_seg20_packed_with_sp_hint(
    packed_seq: &[u8],
    seq_len: usize,
    may_have_sp: bool,
) -> u16 {
    let termini = if may_have_sp {
        SequenceTermini::BOTH_INTACT
    } else {
        SequenceTermini::NONE
    };
    longest_idr_seg20_packed_with_sp_override(
        packed_seq,
        seq_len,
        termini,
        SignalPeptideOverride::Predicted,
    )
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
    let residues = slice.residues();
    if residues.len() < HESSA_TM_MIN_LEN {
        return ConstructTopologyMetrics::default();
    }
    let sp = resolve_signal_peptide_residues(slice, sp_override);
    let sp_end = usize::from(sp.cleavage_end).min(residues.len());
    let mature = &residues[sp_end..];
    let tm_helices = count_tm_helices_19_from_slice(mature);
    let coiled_coils = count_coiled_coils_28(residues);
    let longest_idr = longest_idr_seg20_from_slice(mature);
    ConstructTopologyMetrics {
        has_signal_peptide: sp.has_signal_peptide,
        signal_peptide_end: sp.cleavage_end,
        tm_helices,
        coiled_coils,
        longest_idr,
    }
}

/// Terminus-aware 5-bit packed construct-topology evaluator (`INV-TERMINUS-BIOPHYS-GATING-2`).
#[inline]
#[must_use]
pub fn eval_construct_topology_packed_with_termini(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
) -> ConstructTopologyMetrics {
    eval_construct_topology_packed_with_sp(
        packed_seq,
        seq_len,
        termini,
        SignalPeptideOverride::Predicted,
    )
}

/// Terminus-aware 5-bit packed construct-topology evaluator honoring an explicit
/// [`SignalPeptideOverride`].
#[inline]
#[must_use]
pub fn eval_construct_topology_packed_with_sp(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
    sp_override: SignalPeptideOverride,
) -> ConstructTopologyMetrics {
    if seq_len < HESSA_TM_MIN_LEN || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return ConstructTopologyMetrics::default();
    }
    with_unpacked_5bit_codes(packed_seq, seq_len, |codes| {
        let sp = resolve_signal_peptide_from_codes(
            &codes[..seq_len.min(SP_UNPACK_WINDOW)],
            seq_len,
            termini.has_intact_n_term(),
            sp_override,
        );
        let sp_end = usize::from(sp.cleavage_end).min(seq_len);
        let tm_helices = count_tm_helices_from_codes(&codes[sp_end..]);
        let mut cc_state = CoiledCoilRingState::new();
        let mut idr_state = SegIdrRingState::new();
        for (pos, &code) in codes.iter().enumerate() {
            if pos >= sp_end {
                idr_state.step(code);
            }
            cc_state.step(code);
        }
        ConstructTopologyMetrics {
            has_signal_peptide: sp.has_signal_peptide,
            signal_peptide_end: sp.cleavage_end,
            tm_helices,
            coiled_coils: cc_state.count,
            longest_idr: idr_state.max_idr_len,
        }
    })
}
