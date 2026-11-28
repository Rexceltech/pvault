//! N- and C-terminal polypeptide sub-window biophysics and 64-bit associative SWAR LUT kernels.

use super::super::{
    KYTE_DOOLITTLE_TENTHS_32, Q74_ARG, Q74_ASP, Q74_CYS, Q74_GLU, Q74_HIS, Q74_LYS, Q74_SEC,
    Q74_SIDECHAIN_32, Q74_TYR, Residue, q74_c_term, q74_n_term,
};
use crate::packed::{packed_5bit_byte_len, unpack_5bit_residue_at};
use crate::types::SequenceTermini;
use serde::{Deserialize, Serialize};

/// Returns the `ExPASy` Bjellqvist (1993, 1994) Henderson-Hasselbalch partial electrostatic charge
/// of `res` at physiological $\text{pH } 7.4$, including residue-specific N-terminal and
/// C-terminal backbone group contributions and Selenocysteine (`U`, `pKa = 5.20`).
#[inline]
#[must_use]
pub const fn residue_charge_ph74(res: Residue, is_n_term: bool, is_c_term: bool) -> f32 {
    let sc = match res {
        Residue::K => Q74_LYS,
        Residue::R => Q74_ARG,
        Residue::H => Q74_HIS,
        Residue::D => Q74_ASP,
        Residue::E => Q74_GLU,
        Residue::U => Q74_SEC,
        Residue::C => Q74_CYS,
        Residue::Y => Q74_TYR,
        _ => 0.0,
    };
    let n_q = if is_n_term {
        q74_n_term(Some(res))
    } else {
        0.0
    };
    let c_q = if is_c_term {
        q74_c_term(Some(res))
    } else {
        0.0
    };
    sc + n_q + c_q
}

/// Default canonical residue length (`24`) for N/C-terminal biophysical window predicates.
pub const DEFAULT_TERMINAL_WINDOW_LEN: u8 = 24;
/// Minimum supported residue length (`8`) for N/C-terminal biophysical window predicates.
pub const MIN_TERMINAL_WINDOW_LEN: u8 = 8;
/// Maximum supported residue length (`64`) for N/C-terminal biophysical window predicates.
pub const MAX_TERMINAL_WINDOW_LEN: u8 = 64;

/// Closed 2-variant ADT selecting either the N-terminal (`0..W`) or C-terminal (`(L - W)..L`)
/// polypeptide sub-window (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminusKind {
    NTerm = 1,
    CTerm = 2,
}

const _: () = assert!(core::mem::size_of::<TerminusKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminusKind>>() == 1);

impl TerminusKind {
    /// Returns `true` iff this terminus (`N` or `C`) is marked intact in `termini` (`INV-TERMINUS-PROVENANCE-1`).
    #[inline]
    #[must_use]
    pub const fn is_intact_in(self, termini: crate::types::SequenceTermini) -> bool {
        match self {
            Self::NTerm => termini.has_intact_n_term(),
            Self::CTerm => termini.has_intact_c_term(),
        }
    }
}

/// Closed 2-variant ADT selecting the biophysical metric evaluated over a terminal sub-window
/// (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalMetricKind {
    Gravy = 1,
    NetChargePh74 = 2,
}

const _: () = assert!(core::mem::size_of::<TerminalMetricKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminalMetricKind>>() == 1);

/// Cohesive 5-bit packed sequence sub-window descriptor (`[start_0based, start_0based + slice_len)`)
/// inside a packed chain of length `chain_len` (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Copy, Clone, Debug)]
pub struct PackedSubwindowSlice<'a> {
    pub packed_seq: &'a [u8],
    pub chain_len: usize,
    pub start_0based: usize,
    pub slice_len: usize,
}

/// Exact biophysical metrics computed on the fly over an N- or C-terminal polypeptide sub-window
/// (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerminalBiophysMetrics {
    pub gravy: f32,
    pub net_charge_ph74: f32,
}

impl TerminalBiophysMetrics {
    /// Selects the scalar value corresponding to `metric`.
    #[inline]
    #[must_use]
    pub const fn metric_value(self, metric: TerminalMetricKind) -> f32 {
        match metric {
            TerminalMetricKind::Gravy => self.gravy,
            TerminalMetricKind::NetChargePh74 => self.net_charge_ph74,
        }
    }
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph74` ($\text{pH } 7.4$)
/// over the N-terminal (`0..W`) or C-terminal (`(L - W)..L`) sub-window of a 5-bit packed sequence
/// (`W = min(window_len as usize, seq_len)`) using bit-shifted 8-residue SWAR unpacking
/// (`INV-SWAR-TERMINAL-BIOPHYS-2`), adding `Q74_N_TERM` / `Q74_C_TERM` strictly when the
/// corresponding terminus is marked intact in `termini`.
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_packed(
    packed_seq: &[u8],
    seq_len: usize,
    terminus: TerminusKind,
    window_len: u8,
    termini: SequenceTermini,
) -> TerminalBiophysMetrics {
    if seq_len == 0 || window_len == 0 || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(seq_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => seq_len - w_len,
    };
    let acc = accum_terminal_window_packed(packed_seq, rel_start, w_len);
    let n_term_res = (rel_start == 0 && termini.has_intact_n_term())
        .then(|| unpack_5bit_residue_at(packed_seq, 0))
        .flatten();
    let c_term_res = (rel_start + w_len == seq_len && termini.has_intact_c_term())
        .then(|| unpack_5bit_residue_at(packed_seq, seq_len - 1))
        .flatten();
    finalize_terminal_metrics(TerminalFinalizeInput {
        acc,
        w_len,
        rel_start,
        slice_len: seq_len,
        termini,
        n_term_res,
        c_term_res,
    })
}

const TERMINAL_Q74_SCALE: f64 = 8_388_608.0; // 2^23
const TERMINAL_KD_BIAS: i32 = 45;

/// Precomputed branchless affine `(1.0 / (10.0 * n), -4.5)` FMA factors for `n in 0..=255`
/// (`(0.0, 0.0)` at `n == 0`), replacing `canon_count * 45`, `canon_count == 0` branching, and
/// runtime `divss` on the critical path of [`finalize_terminal_metrics`] with a single `f64::mul_add`.
const TERMINAL_GRAVY_AFFINE_F64_256: [(f64, f64); 256] = {
    let mut lut = [(0.0f64, 0.0f64); 256];
    let mut n = 1usize;
    while n < 256 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "n in 1..=255 fits losslessly in IEEE-754 f64"
        )]
        let denom = 10.0 * (n as f64);
        lut[n] = (1.0 / denom, -4.5);
        n += 1;
    }
    lut
};

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "For canonical codes 0..20, is_canon=1 and KYTE_DOOLITTLE_TENTHS_32 in -45..=45 gives kd_biased in 0..=90 (sum <= 255*90 = 22_950 < 2^16); for non-canonical codes 20..32, is_canon=0 and kd_biased=0; Q74_SIDECHAIN_32 in [-0.9997, +0.9999] gives q_biased in 2_652..=16_777_084 (sum <= 255*16_777_084 < 2^32)"
)]
const fn build_terminal_biophys_lut_32() -> [u64; 32] {
    let mut lut = [0u64; 32];
    let mut i = 0;
    while i < 32 {
        let (is_canon, kd_biased) = if i < 20 {
            (
                1u64,
                (KYTE_DOOLITTLE_TENTHS_32[i] as i32 + TERMINAL_KD_BIAS) as u64,
            )
        } else {
            (0u64, 0u64)
        };
        let q_biased = ((Q74_SIDECHAIN_32[i] + 1.0) as f64 * TERMINAL_Q74_SCALE + 0.5) as u64;
        lut[i] = (is_canon << 48) | (kd_biased << 32) | q_biased;
        i += 1;
    }
    lut
}

/// Combined 64-bit 3-lane SWAR lookup table packing canonical residue indicator (`1` for `0..20`,
/// `0` for `20..32` in bits `48..56`), biased Kyte-Doolittle hydropathy (`kd_tenths + 45` for
/// canonical residues, `0` for non-canonical residues in bits `32..48`), and Q8.23 fixed-point
/// biased side-chain charge (`round((q74 + 1.0) * 2^23)` in bits `0..32`) so each residue
/// accumulates canonical count, GRAVY numerator, and pH 7.4 charge in a single associative `u64`
/// integer add with zero inter-lane carry for all `w_len <= 255`.
const TERMINAL_BIOPHYS_LUT_32: [u64; 32] = build_terminal_biophys_lut_32();

const fn build_terminal_biophys_pair_lut_1024() -> [u64; 1024] {
    let mut lut = [0u64; 1024];
    let mut r0 = 0;
    while r0 < 32 {
        let e0 = TERMINAL_BIOPHYS_LUT_32[r0];
        let mut r1 = 0;
        while r1 < 32 {
            lut[r0 | (r1 << 5)] = e0 + TERMINAL_BIOPHYS_LUT_32[r1];
            r1 += 1;
        }
        r0 += 1;
    }
    lut
}

/// 10-bit (2-residue dipeptide) SWAR lookup table (`8 KiB`) mapping `(r0) | (r1 << 5)` to the
/// sum of their packed `(kd_biased << 32) | q_biased` entries, halving LUT loads and shifts per
/// 8-residue (40-bit) word.
const TERMINAL_BIOPHYS_PAIR_LUT_1024: [u64; 1024] = build_terminal_biophys_pair_lut_1024();

#[inline]
fn sum_w40_lut(w: u64) -> u64 {
    let (i0, i1, i2, i3) = (
        (w & 0x3FF) as usize,
        ((w >> 10) & 0x3FF) as usize,
        ((w >> 20) & 0x3FF) as usize,
        ((w >> 30) & 0x3FF) as usize,
    );
    let p0 = TERMINAL_BIOPHYS_PAIR_LUT_1024[i0];
    let p1 = TERMINAL_BIOPHYS_PAIR_LUT_1024[i1];
    let p2 = TERMINAL_BIOPHYS_PAIR_LUT_1024[i2];
    let p3 = TERMINAL_BIOPHYS_PAIR_LUT_1024[i3];
    (p0 + p1) + (p2 + p3)
}

#[inline]
pub(super) fn unpack_tail_w40(tail_bytes: &[u8], bit_shift: u32) -> u64 {
    let mut tail = [0u8; 8];
    let avail = tail_bytes.len().min(8);
    tail[..avail].copy_from_slice(&tail_bytes[..avail]);
    u64::from_le_bytes(tail) >> bit_shift
}

/// Streams `(pos_0based, code_5bit)` across a validated 5-bit packed sequence of `seq_len` residues
/// (`packed_seq.len() >= packed_5bit_byte_len(seq_len)`) in 8-residue (40-bit) blocks with zero heap allocations.
#[inline]
pub(super) fn visit_packed_5bit_codes(
    packed_seq: &[u8],
    seq_len: usize,
    mut visit: impl FnMut(usize, u8),
) {
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut pos = 0usize;

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let code = (w40 & 0x1F) as u8;
            visit(pos, code);
            pos += 1;
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let code = (w_rem & 0x1F) as u8;
            visit(pos, code);
            pos += 1;
            w_rem >>= 5;
        }
    }
}

#[inline]
fn sum_3x_w40_lut(w0: u64, w1: u64, w2: u64) -> u64 {
    sum_w40_lut(w0) + sum_w40_lut(w1) + sum_w40_lut(w2)
}

fn accum_terminal_window_general(
    packed_seq: &[u8],
    mut byte_idx: usize,
    bit_shift: u32,
    w_len: usize,
) -> u64 {
    let full_blocks = w_len >> 3;
    let rem = w_len & 7;
    let mut acc = 0u64;

    if bit_shift == 0 {
        for s in packed_seq[byte_idx..byte_idx + full_blocks * 5]
            .as_chunks::<5>()
            .0
        {
            let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
            acc += sum_w40_lut(w40);
        }
        byte_idx += full_blocks * 5;
    } else {
        for _ in 0..full_blocks {
            let s = &packed_seq[byte_idx..byte_idx + 6];
            let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let hi16 = u16::from_le_bytes([s[4], s[5]]);
            let raw48 = u64::from(lo32) | (u64::from(hi16) << 32);
            acc += sum_w40_lut(raw48 >> bit_shift);
            byte_idx += 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[byte_idx..], bit_shift);
        for _ in 0..rem {
            let idx = (w_rem & 0x1F) as usize;
            acc += TERMINAL_BIOPHYS_LUT_32[idx];
            w_rem >>= 5;
        }
    }
    acc
}

#[inline]
fn accum_terminal_window_packed(packed_seq: &[u8], abs_start: usize, w_len: usize) -> u64 {
    let bit_pos = abs_start * 5;
    let byte_idx = bit_pos >> 3;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked with 7, so bit_shift is strictly in 0..=7"
    )]
    let bit_shift = (bit_pos & 7) as u32;

    if w_len == 24 {
        let end_byte = (bit_pos + 127) >> 3;
        if let Some(win) = packed_seq.get(byte_idx..end_byte)
            && win.len() >= 15
        {
            let s0 = &win[0..8];
            let s1 = &win[5..13];
            let s2 = &win[win.len() - 8..];
            let w0 = u64::from_le_bytes([s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7]])
                >> bit_shift;
            let w1 = u64::from_le_bytes([s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]])
                >> bit_shift;
            let w2_shift = 24 - ((8 - bit_shift) & 7);
            let w2 = u64::from_le_bytes([s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7]])
                >> w2_shift;
            return sum_3x_w40_lut(w0, w1, w2);
        }
    }

    accum_terminal_window_general(packed_seq, byte_idx, bit_shift, w_len)
}

#[derive(Copy, Clone, Debug)]
struct TerminalFinalizeInput {
    acc: u64,
    w_len: usize,
    rel_start: usize,
    slice_len: usize,
    termini: SequenceTermini,
    n_term_res: Option<Residue>,
    c_term_res: Option<Residue>,
}

#[inline]
fn finalize_terminal_metrics(input: TerminalFinalizeInput) -> TerminalBiophysMetrics {
    let term_charge = (if input.rel_start == 0 && input.termini.has_intact_n_term() {
        f64::from(q74_n_term(input.n_term_res))
    } else {
        0.0
    }) + (if input.rel_start + input.w_len == input.slice_len
        && input.termini.has_intact_c_term()
    {
        f64::from(q74_c_term(input.c_term_res))
    } else {
        0.0
    });

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "w_len <= 255 (from window_len: u8), so canon_count <= 255 fits in bits 48..56, kd_biased_sum <= 255 * 90 = 22_950 fits in bits 32..48 (u16/u32), q_biased_sum <= 255 * 16_777_084 = 4_278_156_420 < u32::MAX (bits 0..32), and bounded GRAVY/charge fit finite f32"
    )]
    let (gravy, net_charge_ph74) = {
        let canon_count = (input.acc >> 48) as u8;
        let kd_biased_sum = ((input.acc >> 32) & 0xFFFF) as u32;
        let (inv_denom, offset) = TERMINAL_GRAVY_AFFINE_F64_256[usize::from(canon_count)];
        let gravy = f64::from(kd_biased_sum).mul_add(inv_denom, offset) as f32;
        let q_biased_sum = (input.acc & 0xFFFF_FFFF) as u32;
        let sidechain_charge =
            f64::from(q_biased_sum) * (1.0 / TERMINAL_Q74_SCALE) - (input.w_len as f64);
        let net_charge_ph74 = (term_charge + sidechain_charge) as f32;
        (gravy, net_charge_ph74)
    };

    TerminalBiophysMetrics {
        gravy,
        net_charge_ph74,
    }
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph74` ($\text{pH } 7.4$)
/// over the N- or C-terminal sub-window of a 5-bit packed sub-chain slice (`sub`) using
/// bit-shifted 8-residue SWAR unpacking (`INV-SWAR-TERMINAL-BIOPHYS-2`), gating residue-specific
/// Bjellqvist N/C-terminal charges on `termini`.
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_subwindow(
    sub: PackedSubwindowSlice<'_>,
    terminus: TerminusKind,
    window_len: u8,
    termini: SequenceTermini,
) -> TerminalBiophysMetrics {
    if sub.slice_len == 0
        || window_len == 0
        || sub.start_0based.saturating_add(sub.slice_len) > sub.chain_len
        || sub.packed_seq.len() < packed_5bit_byte_len(sub.chain_len)
    {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(sub.slice_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => sub.slice_len - w_len,
    };
    let abs_start = sub.start_0based + rel_start;
    let acc = accum_terminal_window_packed(sub.packed_seq, abs_start, w_len);
    let n_term_res = (rel_start == 0 && termini.has_intact_n_term())
        .then(|| unpack_5bit_residue_at(sub.packed_seq, sub.start_0based))
        .flatten();
    let c_term_res = (rel_start + w_len == sub.slice_len && termini.has_intact_c_term())
        .then(|| unpack_5bit_residue_at(sub.packed_seq, sub.start_0based + sub.slice_len - 1))
        .flatten();
    finalize_terminal_metrics(TerminalFinalizeInput {
        acc,
        w_len,
        rel_start,
        slice_len: sub.slice_len,
        termini,
        n_term_res,
        c_term_res,
    })
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph74` ($\text{pH } 7.4$)
/// over the N-terminal (`0..W`) or C-terminal (`(L - W)..L`) sub-window of an unpacked `Residue`
/// slice (`INV-SWAR-TERMINAL-BIOPHYS-2`), gating residue-specific Bjellqvist N/C-terminal charges
/// on `termini`.
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_residues(
    residues: &[Residue],
    terminus: TerminusKind,
    window_len: u8,
    termini: SequenceTermini,
) -> TerminalBiophysMetrics {
    let seq_len = residues.len();
    if seq_len == 0 || window_len == 0 {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(seq_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => seq_len - w_len,
    };
    let mut acc = 0u64;
    for &r in &residues[rel_start..rel_start + w_len] {
        acc += TERMINAL_BIOPHYS_LUT_32[r.as_usize() & 0x1F];
    }
    finalize_terminal_metrics(TerminalFinalizeInput {
        acc,
        w_len,
        rel_start,
        slice_len: seq_len,
        termini,
        n_term_res: residues.first().copied(),
        c_term_res: residues.last().copied(),
    })
}
