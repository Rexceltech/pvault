//! Construct-topology ring-state predictors: von Heijne `AxA` signal peptide cleavage,
//! 19-aa Kyte-Doolittle TM helices, 28-aa Lupas `COILS` (`MTIDK`) heptads, and `SEG20` IDR tracts.

use super::super::{KYTE_DOOLITTLE_TENTHS_32, KYTE_DOOLITTLE_TM_WINDOW, Residue};
use super::terminal::{unpack_tail_w40, visit_packed_5bit_codes};
use crate::packed::packed_5bit_byte_len;
use crate::types::SequenceTermini;
use serde::{Deserialize, Serialize};

/// Kyte-Doolittle 19-residue window sum threshold in tenths (`19 * 16 = 304`, mean $\ge 1.60$)
/// for classifying a putative transmembrane helix segment.
pub const KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS: i32 = 304;

/// Minimum full-chain length (`35` aa) required to classify an N-terminal hydrophobic leader (`aa 1..30`)
/// as a cleavable secretory signal peptide rather than a short standalone hydrophobic peptide.
pub const MIN_SIGNAL_PEPTIDE_SEQ_LEN: usize = 35;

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

/// Cohesive construct-topology evaluation result (`INV-TOPOLOGY-2B-SENTINEL-1`, `INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstructTopologyMetrics {
    /// `true` iff a cleavable N-terminal secretory signal peptide (`aa 1..30`, `seq_len >= 35`) is detected.
    pub has_signal_peptide: bool,
    /// 1-based end residue (`10..=34`, or `0` when `has_signal_peptide == false`) of the N-terminal signal peptide.
    pub signal_peptide_end: u16,
    /// Exact non-overlapping 19-residue transmembrane helix count on the mature chain (`signal_peptide_end..seq_len`).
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

/// Number of N-terminal residues inspected by the von Heijne tripartite signal peptide scanner (`INV-SP-VON-HEIJNE-AXA-1`).
pub const SP_SCAN_WINDOW: usize = 35;

/// von Heijne (1986) Signal Peptidase I `P1` (`-1`) log-odds weight LUT indexed by 5-bit `Residue` code (`0..32`).
///
/// Positive weights (`> 0`) mark catalytically permitted small neutral side chains in the S1 pocket:
/// `Ala (32) > Gly (24) > Ser (22) > Cys (14) > Thr (12)`; all other codes are forbidden (`-64`).
pub const VON_HEIJNE_MINUS1_WEIGHTS_32: [i8; 32] = [
    32,  // A (0)
    14,  // C (1)
    -64, // D (2)
    -64, // E (3)
    -64, // F (4)
    24,  // G (5)
    -64, // H (6)
    -64, // I (7)
    -64, // K (8)
    -64, // L (9)
    -64, // M (10)
    -64, // N (11)
    -64, // P (12)
    -64, // Q (13)
    -64, // R (14)
    22,  // S (15)
    12,  // T (16)
    -64, // V (17)
    -64, // W (18)
    -64, // Y (19)
    -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64,
];

/// von Heijne (1986) Signal Peptidase I `P3` (`-3`) log-odds weight LUT indexed by 5-bit `Residue` code (`0..32`).
///
/// Positive weights (`> 0`) mark catalytically permitted small neutral or aliphatic residues in the S3 pocket:
/// `Ala (28) > Val (24) > Ser (20) > Thr (18) > Cys (16) > Gly (14) > Ile (10) > Leu (8)`; all other codes are forbidden (`-64`).
pub const VON_HEIJNE_MINUS3_WEIGHTS_32: [i8; 32] = [
    28,  // A (0)
    16,  // C (1)
    -64, // D (2)
    -64, // E (3)
    -64, // F (4)
    14,  // G (5)
    -64, // H (6)
    10,  // I (7)
    -64, // K (8)
    8,   // L (9)
    -64, // M (10)
    -64, // N (11)
    -64, // P (12)
    -64, // Q (13)
    -64, // R (14)
    20,  // S (15)
    18,  // T (16)
    24,  // V (17)
    -64, // W (18)
    -64, // Y (19)
    -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64, -64,
];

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
fn is_unbroken_tm_signal_anchor(codes: &[u8; SP_SCAN_WINDOW], h_start: usize) -> bool {
    if h_start + KYTE_DOOLITTLE_TM_WINDOW > SP_SCAN_WINDOW {
        return false;
    }
    let window = &codes[h_start..h_start + KYTE_DOOLITTLE_TM_WINDOW];
    let mut sum19 = 0i32;
    for &c in window {
        if is_sp_charged_or_pro_code(c) || c >= 20 {
            return false;
        }
        sum19 += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(c)]);
    }
    sum19 >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS
        && !window[8..]
            .iter()
            .copied()
            .any(is_sp_c_region_polar_or_turn_code)
}

/// Evaluates the von Heijne tripartite (`n-region`, 8-aa hydrophobic `h-region`, polar `c-region`
/// with `[-3, -1]` `AxA` log-odds weight matrix and `P1' != Pro` gate) signal peptide model on the
/// first 35 residue 5-bit codes (`0..32`) when `seq_len >= MIN_SIGNAL_PEPTIDE_SEQ_LEN` (`35`,
/// `INV-SP-VON-HEIJNE-AXA-1`, `INV-SP-ZERO-ALLOC-2`).
///
/// Returns `Some(cleave_end)` (`10..=34`, 0-based start of mature chain) maximizing the von Heijne
/// cleavage score if a cleavable N-terminal secretory signal peptide is present, or `None` if absent
/// or if the N-terminus is an unbroken transmembrane signal-anchor helix.
#[inline]
#[must_use]
fn signal_peptide_cleavage_from_codes35(codes: &[u8; SP_SCAN_WINDOW]) -> Option<u8> {
    let mut basic_n = 0u8;
    let mut acidic_n = 0u8;
    let mut best_score = i32::MIN;
    let mut best_cleave: Option<u8> = None;

    for h_start in 1usize..=16 {
        let prev = codes[h_start - 1];
        if matches!(prev, 6 | 8 | 14) {
            basic_n += 1;
        } else if matches!(prev, 2 | 3) {
            acidic_n += 1;
        }
        if acidic_n > 1 || basic_n < acidic_n {
            continue;
        }
        let mut h_sum = 0i32;
        let mut h_valid = true;
        for &c in &codes[h_start..h_start + 8] {
            if is_sp_charged_or_pro_code(c) || c >= 20 {
                h_valid = false;
                break;
            }
            h_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(c)]);
        }
        if !h_valid || h_sum < 160 || is_unbroken_tm_signal_anchor(codes, h_start) {
            continue;
        }
        let c_max = (h_start + 16).min(SP_SCAN_WINDOW - 2);
        let mut has_polar_c = false;
        for c_pos in (h_start + 8)..=c_max {
            if is_sp_c_region_polar_or_turn_code(codes[c_pos]) {
                has_polar_c = true;
            }
            if c_pos < h_start + 9 {
                continue;
            }
            let w_m1 = VON_HEIJNE_MINUS1_WEIGHTS_32[usize::from(codes[c_pos] & 0x1F)];
            let w_m3 = VON_HEIJNE_MINUS3_WEIGHTS_32[usize::from(codes[c_pos - 2] & 0x1F)];
            let p2_code = codes[c_pos - 1];
            let p1_prime_code = codes[c_pos + 1];
            if w_m1 <= 0
                || w_m3 <= 0
                || p2_code == 12
                || p1_prime_code == 12
                || (!has_polar_c && !is_sp_c_region_polar_or_turn_code(p1_prime_code))
            {
                continue;
            }
            let local_kd = i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(p2_code & 0x1F)])
                + i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(codes[c_pos] & 0x1F)])
                + i32::from(KYTE_DOOLITTLE_TENTHS_32[usize::from(p1_prime_code & 0x1F)]);
            if local_kd > 50 {
                continue;
            }
            let turn_start = (c_pos.saturating_sub(6)).max(h_start + 6);
            let has_turn_breaker = codes[turn_start..c_pos - 2]
                .iter()
                .any(|&c| matches!(c, 5 | 12 | 15));
            let turn_bonus = if has_turn_breaker { 6 } else { 0 };
            let n_bonus = i32::from(basic_n.saturating_sub(acidic_n)) * 4;
            let score =
                i32::from(w_m1) + i32::from(w_m3) + turn_bonus + n_bonus + (h_sum - 160) / 8
                    - local_kd / 4;
            if score > best_score {
                best_score = score;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "c_pos <= SP_SCAN_WINDOW - 2 == 33 guarantees c_pos + 1 <= 34 fits in u8"
                )]
                {
                    best_cleave = Some((c_pos + 1) as u8);
                }
            }
        }
    }
    best_cleave
}

/// Detects a cleavable N-terminal secretory signal peptide within `aa 1..35` (`residues.len() >= 35`),
/// returning the 1-based cleavage end offset (`10..=34`, i.e., 0-based start of the mature chain) as `Option<u16>`.
#[inline]
#[must_use]
pub fn signal_peptide_cleavage_pos(residues: &[Residue]) -> Option<u16> {
    if residues.len() < MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let mut codes = [0u8; SP_SCAN_WINDOW];
    for (slot, &r) in codes.iter_mut().zip(residues.iter().take(SP_SCAN_WINDOW)) {
        *slot = r.as_u8() & 0x1F;
    }
    signal_peptide_cleavage_from_codes35(&codes).map(u16::from)
}

/// Detects a cleavable N-terminal secretory signal peptide within `aa 1..35` (`seq_len >= 35`)
/// directly from a 5-bit packed `.pvpack` sequence slice with zero heap allocations.
#[inline]
#[must_use]
pub fn signal_peptide_cleavage_pos_packed(packed_seq: &[u8], seq_len: usize) -> Option<u16> {
    if seq_len < MIN_SIGNAL_PEPTIDE_SEQ_LEN || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return None;
    }
    let mut codes = [0u8; SP_SCAN_WINDOW];
    for (blk, chunk) in packed_seq[..20].as_chunks::<5>().0.iter().enumerate() {
        let lo32 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(chunk[4]) << 32);
        let base = blk * 8;
        for k in 0..8 {
            codes[base + k] = (w40 & 0x1F) as u8;
            w40 >>= 5;
        }
    }
    let mut w_tail = unpack_tail_w40(&packed_seq[20..], 0);
    for slot in codes.iter_mut().skip(32) {
        *slot = (w_tail & 0x1F) as u8;
        w_tail >>= 5;
    }
    signal_peptide_cleavage_from_codes35(&codes).map(u16::from)
}

#[derive(Copy, Clone)]
struct TmRingState {
    ring: [i16; KYTE_DOOLITTLE_TM_WINDOW],
    ring_pos: usize,
    win_len: u8,
    seq_pos: usize,
    window_sum: i32,
    span_start: usize,
    last_end_pos: usize,
    count: u8,
}

impl TmRingState {
    #[inline]
    const fn new() -> Self {
        Self {
            ring: [0i16; KYTE_DOOLITTLE_TM_WINDOW],
            ring_pos: 0,
            win_len: 0,
            seq_pos: 0,
            window_sum: 0,
            span_start: 0,
            last_end_pos: 0,
            count: 0,
        }
    }

    #[inline]
    fn record_tm_window(&mut self) {
        let win_end = self.seq_pos + 1;
        let win_start = win_end + 1 - KYTE_DOOLITTLE_TM_WINDOW;
        if self.last_end_pos != 0
            && win_start <= self.last_end_pos + 1
            && (win_end - self.span_start + 1) <= 2 * KYTE_DOOLITTLE_TM_WINDOW
        {
            self.last_end_pos = win_end;
        } else {
            self.count = self.count.saturating_add(1);
            self.span_start = win_start;
            self.last_end_pos = win_end;
        }
    }

    #[inline]
    fn step(&mut self, kd10: i16) {
        if usize::from(self.win_len) < KYTE_DOOLITTLE_TM_WINDOW {
            self.ring[self.ring_pos] = kd10;
            self.window_sum += i32::from(kd10);
            self.ring_pos += 1;
            self.win_len += 1;
            if usize::from(self.win_len) == KYTE_DOOLITTLE_TM_WINDOW {
                self.ring_pos = 0;
                if self.window_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS {
                    self.record_tm_window();
                }
            }
        } else {
            self.window_sum += i32::from(kd10) - i32::from(self.ring[self.ring_pos]);
            self.ring[self.ring_pos] = kd10;
            self.ring_pos += 1;
            if self.ring_pos == KYTE_DOOLITTLE_TM_WINDOW {
                self.ring_pos = 0;
            }
            if self.window_sum >= KYTE_DOOLITTLE_TM_THRESHOLD_TENTHS {
                self.record_tm_window();
            }
        }
        self.seq_pos += 1;
    }
}

/// Counts continuous merged 19-residue transmembrane helix segments (Kyte-Doolittle mean
/// hydropathy $\ge 1.60$, i.e. 19-residue tenths sum $\ge 304$, splitting helical hairpins $> 38\text{ aa}$)
/// across the mature chain of `residues` assuming intact termini (`SequenceTermini::BOTH_INTACT`)
/// in $O(L)$ with zero heap allocations.
#[inline]
#[must_use]
pub fn count_tm_helices_19(residues: &[Residue]) -> u8 {
    count_tm_helices_19_with_termini(residues, SequenceTermini::BOTH_INTACT)
}

/// Terminus-aware transmembrane helix counter (`INV-TERMINUS-BIOPHYS-GATING-2`):
/// excises a cleavable N-terminal signal peptide (`0..sp_end`) **iff** `termini.has_intact_n_term()`.
#[inline]
#[must_use]
pub fn count_tm_helices_19_with_termini(residues: &[Residue], termini: SequenceTermini) -> u8 {
    let start = if termini.has_intact_n_term() {
        usize::from(signal_peptide_cleavage_pos(residues).unwrap_or(0))
    } else {
        0
    };
    count_tm_helices_19_from_slice(&residues[start..])
}

#[inline]
#[must_use]
pub(in crate::biophysics) fn count_tm_helices_19_from_slice(mature: &[Residue]) -> u8 {
    if mature.len() < KYTE_DOOLITTLE_TM_WINDOW {
        return 0;
    }
    let mut state = TmRingState::new();
    for &r in mature {
        state.step(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    state.count
}

/// Counts greedy non-overlapping 19-residue transmembrane helix segments (Kyte-Doolittle mean
/// hydropathy $\ge 1.60$, i.e. 19-residue tenths sum $\ge 304$) across the mature chain of a
/// 5-bit packed `.pvpack` residue slice assuming `SequenceTermini::BOTH_INTACT`.
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed(packed_seq: &[u8], seq_len: usize) -> u8 {
    count_tm_helices_19_packed_with_termini(packed_seq, seq_len, SequenceTermini::BOTH_INTACT)
}

/// Terminus-aware 5-bit packed transmembrane helix counter (`INV-TERMINUS-BIOPHYS-GATING-2`):
/// runs von Heijne `signal_peptide_cleavage_pos_packed` **iff** `termini.has_intact_n_term()`.
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed_with_termini(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
) -> u8 {
    count_tm_helices_19_packed_with_sp_hint(packed_seq, seq_len, termini.has_intact_n_term())
}

/// Evaluates 5-bit packed transmembrane helix count, running `signal_peptide_cleavage_pos_packed`
/// only when `may_have_sp` is `true` (e.g. `termini.has_intact_n_term() && soa.has_signal_peptide(seq_id)`).
#[inline]
#[must_use]
pub fn count_tm_helices_19_packed_with_sp_hint(
    packed_seq: &[u8],
    seq_len: usize,
    may_have_sp: bool,
) -> u8 {
    if seq_len < KYTE_DOOLITTLE_TM_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let sp_end = if may_have_sp {
        usize::from(signal_peptide_cleavage_pos_packed(packed_seq, seq_len).unwrap_or(0))
    } else {
        0
    };
    if seq_len.saturating_sub(sp_end) < KYTE_DOOLITTLE_TM_WINDOW {
        return 0;
    }
    let mut state = TmRingState::new();
    visit_packed_5bit_codes(packed_seq, seq_len, |pos, code| {
        if pos >= sp_end {
            state.step(KYTE_DOOLITTLE_TENTHS_32[usize::from(code)]);
        }
    });
    state.count
}

/// Scaled Lupas, Van Dyke & Stock (1991) / Lupas (1996) `2.5x` core-weighted `COILS` (`MTIDK`)
/// heptad repeat log-odds matrix (`[a, b, c, d, e, f, g, 0]` per residue `0..32`, `256 bytes` = `4` cache lines,
/// `INV-CC-LUPAS96-CORE-BALANCE-1`).
///
/// Core positions `a` (`0`) and `d` (`3`) carry `2.5x` weight relative to the 5 solvent-exposed positions
/// (`b, c, e, f, g`), strongly favoring branched/aliphatic hydrophobes (`L, I, V, M`), penalizing Alanine (`A`)
/// and charged/helix-breaking residues (`D, E, K, R, G, P`), and bounding the maximum 20-residue solvent sum in
/// a 28-residue window to `<= 212 < 240` (`COILED_COIL_28_THRESHOLD`). Neither transmembrane helices (`LLLL...`),
/// homopolymeric charged IDRs (`EEEE...`), nor monomeric Alanine-core charged helices (`(AEEAKKE)_4`) can cross
/// `COILED_COIL_28_THRESHOLD` without true hydrophobic core residues at `a` and `d`.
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
    [-16, -16, -16, -16, -16, -16, -16, 0], // J (21)
    [-16, -16, -16, -16, -16, -16, -16, 0], // O (22)
    [-16, -16, -16, -16, -16, -16, -16, 0], // U (23)
    [-16, -16, -16, -16, -16, -16, -16, 0], // X (24)
    [-16, -16, -16, -16, -16, -16, -16, 0], // Z (25)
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
/// across the mature chain of `residues` assuming `SequenceTermini::BOTH_INTACT`
/// in $O(L)$ with zero heap allocations and zero floating-point ops (`INV-TOPOLOGY-INTEGER-LUT-KERNELS-4`).
#[inline]
#[must_use]
pub fn longest_idr_seg20(residues: &[Residue]) -> u16 {
    longest_idr_seg20_with_termini(residues, SequenceTermini::BOTH_INTACT)
}

/// Terminus-aware `SEG` 20-residue longest IDR evaluator (`INV-TERMINUS-BIOPHYS-GATING-2`):
/// excises a cleavable N-terminal signal peptide (`0..sp_end`) **iff** `termini.has_intact_n_term()`.
#[inline]
#[must_use]
pub fn longest_idr_seg20_with_termini(residues: &[Residue], termini: SequenceTermini) -> u16 {
    let start = if termini.has_intact_n_term() {
        usize::from(signal_peptide_cleavage_pos(residues).unwrap_or(0))
    } else {
        0
    };
    longest_idr_seg20_from_slice(&residues[start..])
}

/// Alias for [`longest_idr_seg20`] evaluating the longest mature-chain Wootton-Federhen `SEG`
/// 20-residue low-complexity / intrinsically disordered region across `residues`.
#[inline]
#[must_use]
pub fn longest_idr_seg20_residues(residues: &[Residue]) -> u16 {
    longest_idr_seg20(residues)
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

/// Computes the exact residue length (`0..=65535`) of the longest contiguous Wootton-Federhen `SEG`
/// 20-residue low-complexity / intrinsically disordered region ($H_{20} \le 2.20\text{ bits}$)
/// across the mature chain of a 5-bit packed `.pvpack` sequence slice assuming `SequenceTermini::BOTH_INTACT`.
#[inline]
#[must_use]
pub fn longest_idr_seg20_packed(packed_seq: &[u8], seq_len: usize) -> u16 {
    longest_idr_seg20_packed_with_termini(packed_seq, seq_len, SequenceTermini::BOTH_INTACT)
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
    longest_idr_seg20_packed_with_sp_hint(packed_seq, seq_len, termini.has_intact_n_term())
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
    if seq_len < SEG_IDR_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0;
    }
    let sp_end = if may_have_sp {
        usize::from(signal_peptide_cleavage_pos_packed(packed_seq, seq_len).unwrap_or(0))
    } else {
        0
    };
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

/// Evaluates all four construct-topology sequence properties (`has_signal_peptide`,
/// `signal_peptide_end`, mature-chain `tm_helices`, `coiled_coils`, and `longest_idr`)
/// across `residues` assuming `SequenceTermini::BOTH_INTACT`.
#[inline]
#[must_use]
pub fn eval_construct_topology_residues(residues: &[Residue]) -> ConstructTopologyMetrics {
    eval_construct_topology_residues_with_termini(residues, SequenceTermini::BOTH_INTACT)
}

/// Terminus-aware construct-topology evaluator (`INV-TERMINUS-BIOPHYS-GATING-2`):
/// detects and excises an N-terminal signal peptide **iff** `termini.has_intact_n_term()`.
#[inline]
#[must_use]
pub fn eval_construct_topology_residues_with_termini(
    residues: &[Residue],
    termini: SequenceTermini,
) -> ConstructTopologyMetrics {
    if residues.len() < KYTE_DOOLITTLE_TM_WINDOW {
        return ConstructTopologyMetrics::default();
    }
    let sp_end = if termini.has_intact_n_term() {
        signal_peptide_cleavage_pos(residues).unwrap_or(0)
    } else {
        0
    };
    let mature = &residues[usize::from(sp_end)..];
    let tm_helices = count_tm_helices_19_from_slice(mature);
    let coiled_coils = count_coiled_coils_28(residues);
    let longest_idr = longest_idr_seg20_from_slice(mature);
    ConstructTopologyMetrics {
        has_signal_peptide: sp_end > 0,
        signal_peptide_end: sp_end,
        tm_helices,
        coiled_coils,
        longest_idr,
    }
}

/// Evaluates all four construct-topology sequence properties (`has_signal_peptide`,
/// `signal_peptide_end`, mature-chain `tm_helices`, `coiled_coils`, and `longest_idr`)
/// directly from a 5-bit packed `.pvpack` sequence slice assuming `SequenceTermini::BOTH_INTACT`.
#[inline]
#[must_use]
pub fn eval_construct_topology_packed(
    packed_seq: &[u8],
    seq_len: usize,
) -> ConstructTopologyMetrics {
    eval_construct_topology_packed_with_termini(packed_seq, seq_len, SequenceTermini::BOTH_INTACT)
}

/// Terminus-aware 5-bit packed construct-topology evaluator (`INV-TERMINUS-BIOPHYS-GATING-2`).
#[inline]
#[must_use]
pub fn eval_construct_topology_packed_with_termini(
    packed_seq: &[u8],
    seq_len: usize,
    termini: SequenceTermini,
) -> ConstructTopologyMetrics {
    if seq_len < KYTE_DOOLITTLE_TM_WINDOW || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return ConstructTopologyMetrics::default();
    }
    let sp_end = if termini.has_intact_n_term() {
        signal_peptide_cleavage_pos_packed(packed_seq, seq_len).unwrap_or(0)
    } else {
        0
    };
    let sp_end_usize = usize::from(sp_end);
    let mut tm_state = TmRingState::new();
    let mut cc_state = CoiledCoilRingState::new();
    let mut idr_state = SegIdrRingState::new();

    visit_packed_5bit_codes(packed_seq, seq_len, |pos, code| {
        if pos >= sp_end_usize {
            tm_state.step(KYTE_DOOLITTLE_TENTHS_32[usize::from(code)]);
            idr_state.step(code);
        }
        cc_state.step(code);
    });

    ConstructTopologyMetrics {
        has_signal_peptide: sp_end > 0,
        signal_peptide_end: sp_end,
        tm_helices: tm_state.count,
        coiled_coils: cc_state.count,
        longest_idr: idr_state.max_idr_len,
    }
}
