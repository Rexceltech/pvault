//! Deterministic, Pure-Safe-Rust $O(L)$ 18-Channel 1D Biophysical Feature Builder
//! (`pvault_core::biophysics::pvtopo::biophys_1d`, `INV-TOPO-V4-BIOPHYS-1D-2`).
//!
//! Computes 18 strictly finite, strictly bounded (`[-1, 1]` or `[0, 1]`), length-invariant
//! per-residue biophysical channels directly from canonical `0..=20` amino acid tokens
//! (`0..=19` = `A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y`, `20` = `X`), matching
//! `pvault/scripts/topo_train/biophys_1d.py` bit-for-bit using `f64` intermediate accumulators
//! and final `f32` casts.
//!
//! Peer-reviewed references:
//! - Hessa et al. (2007) *Nature* 450:1026-1030 (`L = 19` biological translocon $\Delta G_{\text{app}}$).
//! - Kyte & Doolittle (1982) *J. Mol. Biol.* 157(1):105-132 (hydropathy scale).
//! - Eisenberg et al. (1984) *J. Mol. Biol.* 179(1):125-142 (consensus hydrophobicity & $\mu_\alpha, \mu_\beta$).
//! - von Heijne (1986) *EMBO J.* 5:3021-3027; (1986) *NAR* 14:4683-4690; (1992) *J. Mol. Biol.* 225:487-494.
//! - Claros & Vincens (1996) *Eur. J. Biochem.* 241:779-786; Fukasawa et al. (2015) *MCP* 14:1113-1126.
//! - Berks (1996) *Mol. Microbiol.* 22:393-404; Bendtsen et al. (2005) *BMC Bioinformatics* 6:167.
//! - Struyve et al. (1991) *J. Mol. Biol.* 218:141-148; Kutik et al. (2008) *Cell* 132:1011-1024.

use crate::biophysics::composition::{HESSA_DG_MCAL, VON_HEIJNE_EUK_PSSM, VON_HEIJNE_PRO_PSSM};

/// Number of deterministic 1D biophysical feature channels appended to `PVTOPO04` inputs.
pub const BIOPHYS_1D_CHANNELS: usize = 18;

const AA_A: u8 = 0;
const AA_C: u8 = 1;
const AA_D: u8 = 2;
const AA_E: u8 = 3;
const AA_F: u8 = 4;
const AA_G: u8 = 5;
const AA_I: u8 = 7;
const AA_K: u8 = 8;
const AA_L: u8 = 9;
const AA_M: u8 = 10;
const AA_P: u8 = 12;
const AA_R: u8 = 14;
const AA_S: u8 = 15;
const AA_T: u8 = 16;
const AA_V: u8 = 17;
const AA_W: u8 = 18;
const AA_Y: u8 = 19;

const HESSA_C0_F64: f64 = 0.270_45;
const HESSA_LEN_CORR_19_MCAL_F64: f64 = 3.0;

/// Kyte & Doolittle (1982) hydropathy index (`0..=19` canonical + `20` Unknown = `0.0`).
const KYTE_DOOLITTLE_21: [f64; 21] = [
    1.8,  // A (0)
    2.5,  // C (1)
    -3.5, // D (2)
    -3.5, // E (3)
    2.8,  // F (4)
    -0.4, // G (5)
    -3.2, // H (6)
    4.5,  // I (7)
    -3.9, // K (8)
    3.8,  // L (9)
    1.9,  // M (10)
    -3.5, // N (11)
    -1.6, // P (12)
    -3.5, // Q (13)
    -4.5, // R (14)
    -0.8, // S (15)
    -0.7, // T (16)
    4.2,  // V (17)
    -0.9, // W (18)
    -1.3, // Y (19)
    0.0,  // X (20)
];

/// Eisenberg et al. (1984) Table I normalized consensus hydrophobicity (`0..=19` + `20` Unknown = `0.0`).
const EISENBERG_1984_21: [f64; 21] = [
    0.62,  // A (0)
    0.29,  // C (1)
    -0.90, // D (2)
    -0.74, // E (3)
    1.19,  // F (4)
    0.48,  // G (5)
    -0.40, // H (6)
    1.38,  // I (7)
    -1.50, // K (8)
    1.06,  // L (9)
    0.64,  // M (10)
    -0.78, // N (11)
    0.12,  // P (12)
    -0.85, // Q (13)
    -2.53, // R (14)
    -0.18, // S (15)
    -0.05, // T (16)
    1.08,  // V (17)
    0.81,  // W (18)
    0.26,  // Y (19)
    0.0,   // X (20)
];

/// Exact period-18 `cos(k * 100 deg)` LUT in `f64` matching `NumPy` `np.cos(arange(18) * 100 * pi / 180)`.
const COS_100_PERIOD18: [f64; 18] = [
    1.0,
    -0.173_648_177_666_930_33,
    -0.939_692_620_785_908_3,
    0.5,
    0.766_044_443_118_978,
    -0.766_044_443_118_978,
    -0.5,
    0.939_692_620_785_908_4,
    0.173_648_177_666_930_47,
    -1.0,
    0.173_648_177_666_929_78,
    0.939_692_620_785_908_5,
    -0.5,
    -0.766_044_443_118_977_9,
    0.766_044_443_118_977_8,
    0.5,
    -0.939_692_620_785_908_1,
    -0.173_648_177_666_930_78,
];

/// Exact period-18 `sin(k * 100 deg)` LUT in `f64` matching `NumPy` `np.sin(arange(18) * 100 * pi / 180)`.
const SIN_100_PERIOD18: [f64; 18] = [
    0.0,
    0.984_807_753_012_208,
    -0.342_020_143_325_668_9,
    -0.866_025_403_784_438_6,
    0.642_787_609_686_539_4,
    0.642_787_609_686_539_4,
    -0.866_025_403_784_438_6,
    -0.342_020_143_325_668_6,
    0.984_807_753_012_208,
    0.0,
    -0.984_807_753_012_208_1,
    0.342_020_143_325_668_2,
    0.866_025_403_784_438_8,
    -0.642_787_609_686_539_5,
    -0.642_787_609_686_539_7,
    0.866_025_403_784_438_5,
    0.342_020_143_325_669_27,
    -0.984_807_753_012_208,
];

#[inline]
const fn hessa_dg_19_mcal(k: usize, aa: u8) -> f64 {
    // Column 20 in `aa_u8` (`X`) maps to column 25 (`X`) in `HESSA_DG_MCAL[0]`.
    let lut_col = if aa < 20 { aa as usize } else { 25 };
    HESSA_DG_MCAL[0][k][lut_col] as f64
}

#[inline]
const fn net_charge(aa: u8) -> f64 {
    match aa {
        AA_K | AA_R => 1.0,
        AA_D | AA_E => -1.0,
        _ => 0.0,
    }
}

#[inline]
const fn mtp_comp(aa: u8) -> f64 {
    match aa {
        AA_R | AA_S | AA_L => 1.0,
        AA_D | AA_E => -1.0,
        _ => 0.0,
    }
}

#[inline]
fn vh_mean_row(row_idx: usize, aa: u8) -> f64 {
    let col = if aa < 20 { aa as usize } else { 20 };
    f64::midpoint(
        f64::from(VON_HEIJNE_EUK_PSSM[row_idx][col]),
        f64::from(VON_HEIJNE_PRO_PSSM[row_idx][col]),
    )
}

#[inline]
const fn is_axa_p3(aa: u8) -> bool {
    matches!(aa, AA_A | AA_G | AA_S | AA_V | AA_T | AA_I | AA_L)
}

#[inline]
const fn is_axa_p1(aa: u8) -> bool {
    matches!(aa, AA_A | AA_G | AA_S | AA_T | AA_C)
}

#[inline]
const fn is_lipo_m3(aa: u8) -> bool {
    matches!(aa, AA_L | AA_V | AA_I)
}

#[inline]
const fn is_lipo_m2(aa: u8) -> bool {
    matches!(aa, AA_A | AA_S | AA_T | AA_V | AA_I)
}

#[inline]
const fn is_lipo_m1(aa: u8) -> bool {
    matches!(aa, AA_G | AA_A | AA_S)
}

#[inline]
const fn is_tat_pre(aa: u8) -> bool {
    matches!(aa, AA_S | AA_T)
}

#[inline]
const fn is_tat_hydro(aa: u8) -> bool {
    matches!(aa, AA_F | AA_L | AA_I | AA_V | AA_M)
}

#[inline]
const fn is_beta_arom(aa: u8) -> bool {
    matches!(aa, AA_Y | AA_W | AA_F | AA_L)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "intentional f64 -> f32 feature narrowing matching Python biophys_1d.py astype(np.float32)"
)]
const fn to_f32(v: f64) -> f32 {
    v as f32
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "protein window sizes (<= 65535) fit losslessly in f64 (53-bit mantissa)"
)]
const fn usize_to_f64(n: usize) -> f64 {
    n as f64
}

fn fill_hessa_channel(aa: &[u8], dst: &mut [f32], stride: usize, col_off: usize) {
    let seq_len = aa.len();
    for pos in 0..seq_len {
        let win_lo = pos.saturating_sub(9);
        let win_hi = (pos + 10).min(seq_len);
        let k_start = (win_lo + 9) - pos;
        let win_len = win_hi - win_lo;
        let mut dg_sum = 0.0_f64;
        let mut dg_sin = 0.0_f64;
        let mut dg_cos = 0.0_f64;
        for offset in 0..win_len {
            let win_idx = k_start + offset;
            let dg_val = hessa_dg_19_mcal(win_idx, aa[win_lo + offset]);
            let m18 = win_idx % 18;
            dg_sum += dg_val;
            dg_sin += dg_val * SIN_100_PERIOD18[m18];
            dg_cos += dg_val * COS_100_PERIOD18[m18];
        }
        let scale = if win_len == 19 {
            1.0_f64
        } else {
            19.0_f64 / usize_to_f64(win_len)
        };
        let dg_mcal =
            (dg_sum + HESSA_C0_F64 * dg_sin.hypot(dg_cos)) * scale + HESSA_LEN_CORR_19_MCAL_F64;
        let dg_kcal = dg_mcal * 1.0e-3_f64;
        dst[pos * stride + col_off] = to_f32((-dg_kcal / 5.0_f64).tanh());
    }
}

fn fill_kd_and_charge_window_channels(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    prefix: &mut Vec<f64>,
) {
    let n = aa.len();
    prefix.clear();
    prefix.reserve(n + 1);
    prefix.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &tok in aa {
        acc += KYTE_DOOLITTLE_21[usize::from(tok)];
        prefix.push(acc);
    }

    for i in 0..n {
        let base = i * stride + col_off;
        // ch 1: KD W=9 / 4.5
        let lo4 = i.saturating_sub(4);
        let hi4 = (i + 5).min(n);
        let kd9 = (prefix[hi4] - prefix[lo4]) / usize_to_f64(hi4 - lo4);
        dst[base + 1] = to_f32(kd9 / 4.5_f64);

        // ch 2: KD W=19 / 4.5
        let lo9 = i.saturating_sub(9);
        let hi9 = (i + 10).min(n);
        let kd19 = (prefix[hi9] - prefix[lo9]) / usize_to_f64(hi9 - lo9);
        dst[base + 2] = to_f32(kd19 / 4.5_f64);

        // ch 3: KD step gradient
        if n > 1 {
            let right_lo = (i + 1).min(n);
            let right_hi = (i + 11).min(n);
            let right_cnt = right_hi - right_lo;
            if right_cnt > 0 {
                let left_hi = i + 1;
                let left_mean = (prefix[left_hi] - prefix[lo9]) / usize_to_f64(left_hi - lo9);
                let right_mean = (prefix[right_hi] - prefix[right_lo]) / usize_to_f64(right_cnt);
                dst[base + 3] = to_f32(((right_mean - left_mean) / 9.0_f64).clamp(-1.0, 1.0));
            }
        }
    }

    // Net charge prefix sum -> ch 6 (W=15) & ch 7 (W=45)
    prefix.clear();
    prefix.push(0.0_f64);
    acc = 0.0_f64;
    for &tok in aa {
        acc += net_charge(tok);
        prefix.push(acc);
    }
    for i in 0..n {
        let base = i * stride + col_off;
        let lo7 = i.saturating_sub(7);
        let hi7 = (i + 8).min(n);
        dst[base + 6] = to_f32((prefix[hi7] - prefix[lo7]) / usize_to_f64(hi7 - lo7));

        let lo22 = i.saturating_sub(22);
        let hi22 = (i + 23).min(n);
        dst[base + 7] = to_f32((prefix[hi22] - prefix[lo22]) / usize_to_f64(hi22 - lo22));
    }

    // mTP composition prefix sum -> ch 12 (W=15)
    prefix.clear();
    prefix.push(0.0_f64);
    acc = 0.0_f64;
    for &tok in aa {
        acc += mtp_comp(tok);
        prefix.push(acc);
    }
    for i in 0..n {
        let lo7 = i.saturating_sub(7);
        let hi7 = (i + 8).min(n);
        dst[i * stride + col_off + 12] =
            to_f32((prefix[hi7] - prefix[lo7]) / usize_to_f64(hi7 - lo7));
    }
}

fn fill_eisenberg_moment_channels(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    cs_cos: &mut Vec<f64>,
    cs_sin: &mut Vec<f64>,
    cs_alt: &mut Vec<f64>,
) {
    let n = aa.len();
    cs_cos.clear();
    cs_sin.clear();
    cs_alt.clear();
    cs_cos.reserve(n + 1);
    cs_sin.reserve(n + 1);
    cs_alt.reserve(n + 1);
    cs_cos.push(0.0_f64);
    cs_sin.push(0.0_f64);
    cs_alt.push(0.0_f64);

    let mut acc_c = 0.0_f64;
    let mut acc_s = 0.0_f64;
    let mut acc_a = 0.0_f64;
    for (i, &tok) in aa.iter().enumerate() {
        let h = EISENBERG_1984_21[usize::from(tok)];
        let m18 = i % 18;
        acc_c += h * COS_100_PERIOD18[m18];
        acc_s += h * SIN_100_PERIOD18[m18];
        acc_a += if (i & 1) == 0 { h } else { -h };
        cs_cos.push(acc_c);
        cs_sin.push(acc_s);
        cs_alt.push(acc_a);
    }

    for i in 0..n {
        let base = i * stride + col_off;
        let lo15 = i.saturating_sub(7);
        let hi15 = (i + 8).min(n);
        let w15 = usize_to_f64(hi15 - lo15);
        let mu_alpha = (cs_cos[hi15] - cs_cos[lo15]).hypot(cs_sin[hi15] - cs_sin[lo15]) / w15;
        dst[base + 4] = to_f32((mu_alpha / 1.5_f64).min(1.0_f64));

        let lo9 = i.saturating_sub(4);
        let hi9 = (i + 5).min(n);
        let w9 = usize_to_f64(hi9 - lo9);
        let mu_beta = (cs_alt[hi9] - cs_alt[lo9]).abs() / w9;
        dst[base + 5] = to_f32((mu_beta / 1.5_f64).min(1.0_f64));
    }
}

fn fill_charge_ema_channels(aa: &[u8], dst: &mut [f32], stride: usize, col_off: usize) {
    let g40 = (-1.0_f64 / 40.0_f64).exp();
    let g120 = (-1.0_f64 / 120.0_f64).exp();

    let (mut n40, mut d40, mut n120, mut d120) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &tok) in aa.iter().enumerate() {
        let q = net_charge(tok);
        n40 = g40 * n40 + q;
        d40 = g40 * d40 + 1.0_f64;
        n120 = g120 * n120 + q;
        d120 = g120 * d120 + 1.0_f64;
        let base = i * stride + col_off;
        dst[base + 8] = to_f32(n40 / d40);
        dst[base + 10] = to_f32(n120 / d120);
    }

    (n40, d40, n120, d120) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &tok) in aa.iter().enumerate().rev() {
        let q = net_charge(tok);
        n40 = g40 * n40 + q;
        d40 = g40 * d40 + 1.0_f64;
        n120 = g120 * n120 + q;
        d120 = g120 * d120 + 1.0_f64;
        let base = i * stride + col_off;
        dst[base + 9] = to_f32(n40 / d40);
        dst[base + 11] = to_f32(n120 / d120);
    }
}

fn fill_motif_channels(aa: &[u8], dst: &mut [f32], stride: usize, col_off: usize) {
    let n = aa.len();

    // ch 13: AxA exact & ch 14: von Heijne mean (-3, -1, +1) cleavage score
    if n >= 4 {
        for i in 2..(n - 1) {
            let p3 = aa[i - 2];
            let p1 = aa[i];
            let p1p = aa[i + 1];
            let base = i * stride + col_off;
            if is_axa_p3(p3) && is_axa_p1(p1) && p1p != AA_P {
                dst[base + 13] = 1.0_f32;
            }
            let raw_vh = vh_mean_row(10, p3) + vh_mean_row(12, p1) + vh_mean_row(13, p1p);
            dst[base + 14] = to_f32((raw_vh / 40.0_f64).tanh());
        }

        // ch 15: Prokaryotic Lipobox [LVI][ASTVI][GAS]C
        for idx in 0..(n - 3) {
            if is_lipo_m3(aa[idx])
                && is_lipo_m2(aa[idx + 1])
                && is_lipo_m1(aa[idx + 2])
                && aa[idx + 3] == AA_C
            {
                let c_pos = idx + 3;
                for j in (c_pos - 3)..c_pos {
                    let slot = &mut dst[j * stride + col_off + 15];
                    *slot = slot.max(0.5_f32);
                }
                dst[c_pos * stride + col_off + 15] = 1.0_f32;
            }
        }
    }

    // ch 16: Canonical obligate twin-arginine Tat motif
    if n >= 2 {
        for i in 0..(n - 1) {
            if aa[i] == AA_R && aa[i + 1] == AA_R {
                let s0 = &mut dst[i * stride + col_off + 16];
                *s0 = s0.max(0.5_f32);
                let s1 = &mut dst[(i + 1) * stride + col_off + 16];
                *s1 = s1.max(0.5_f32);
                if i + 3 < n && is_tat_hydro(aa[i + 3]) {
                    let start = if i >= 1 && is_tat_pre(aa[i - 1]) {
                        i - 1
                    } else {
                        i
                    };
                    for j in start..(i + 4) {
                        dst[j * stride + col_off + 16] = 1.0_f32;
                    }
                }
            }
        }
    }

    // ch 17: C-terminal outer-membrane BAM beta-signal (active strictly on pos_from_c < 15)
    if n >= 1 {
        let tail_start = n.saturating_sub(15);
        let tail = &aa[tail_start..n];
        let arom_count = tail.iter().filter(|&&tok| is_beta_arom(tok)).count();
        let arom_frac = usize_to_f64(arom_count) / usize_to_f64(tail.len());
        let has_alt_pair = tail.len() >= 3
            && (0..(tail.len() - 2)).any(|k| is_beta_arom(tail[k]) && is_beta_arom(tail[k + 2]));
        let sig_val = to_f32(0.5_f64 * arom_frac + if has_alt_pair { 0.5_f64 } else { 0.0_f64 });
        for i in tail_start..n {
            dst[i * stride + col_off + 17] = sig_val;
        }
    }
}

/// Reusable `f64` prefix-sum scratch arenas for zero-churn `biophys_1d` computation.
#[derive(Clone, Debug, Default)]
pub struct Biophys1dScratch {
    aa_u8: Vec<u8>,
    prefix_a: Vec<f64>,
    prefix_b: Vec<f64>,
    prefix_c: Vec<f64>,
}

impl Biophys1dScratch {
    /// Releases oversized internal buffers beyond `max_retained_len` residues.
    pub fn shrink_if_oversized(&mut self, max_retained_len: usize) {
        if self.aa_u8.capacity() > max_retained_len {
            self.aa_u8.clear();
            self.aa_u8.shrink_to_fit();
        }
        let p_cap = max_retained_len.saturating_add(1);
        for buf in [&mut self.prefix_a, &mut self.prefix_b, &mut self.prefix_c] {
            if buf.capacity() > p_cap {
                buf.clear();
                buf.shrink_to_fit();
            }
        }
    }

    /// Borrows the internal reusable `aa_u8` buffer.
    #[inline]
    pub(crate) fn aa_buf_mut(&mut self) -> &mut Vec<u8> {
        &mut self.aa_u8
    }
}

/// Populates all 18 deterministic 1D biophysical feature channels for `aa` (`0..=20`) into
/// `dst[i * stride + col_off .. i * stride + col_off + 18]`.
///
/// Caller guarantees `aa` tokens are in `0..=20`, `dst` is zero-initialized on the target slice,
/// and `dst.len() >= aa.len() * stride` with `col_off + BIOPHYS_1D_CHANNELS <= stride`.
pub fn fill_biophys_1d_features_strided(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    scratch: &mut Biophys1dScratch,
) {
    fill_biophys_1d_with_prefix_arenas(
        aa,
        dst,
        stride,
        col_off,
        &mut scratch.prefix_a,
        &mut scratch.prefix_b,
        &mut scratch.prefix_c,
    );
}

/// Zero-allocation variant reading `scratch.aa_u8` directly via disjoint field borrows.
pub(crate) fn fill_biophys_1d_from_scratch_aa(
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    scratch: &mut Biophys1dScratch,
) {
    fill_biophys_1d_with_prefix_arenas(
        &scratch.aa_u8,
        dst,
        stride,
        col_off,
        &mut scratch.prefix_a,
        &mut scratch.prefix_b,
        &mut scratch.prefix_c,
    );
}

fn fill_biophys_1d_with_prefix_arenas(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    prefix_a: &mut Vec<f64>,
    prefix_b: &mut Vec<f64>,
    prefix_c: &mut Vec<f64>,
) {
    if aa.is_empty() {
        return;
    }
    debug_assert!(col_off + BIOPHYS_1D_CHANNELS <= stride);
    debug_assert!(dst.len() >= aa.len() * stride);

    fill_hessa_channel(aa, dst, stride, col_off);
    fill_kd_and_charge_window_channels(aa, dst, stride, col_off, prefix_a);
    fill_eisenberg_moment_channels(aa, dst, stride, col_off, prefix_a, prefix_b, prefix_c);
    fill_charge_ema_channels(aa, dst, stride, col_off);
    fill_motif_channels(aa, dst, stride, col_off);
}

/// Standalone convenience helper computing flat `[L * 18]` `f32` biophysical features.
#[must_use]
pub fn compute_biophys_1d_features(aa: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0_f32; aa.len() * BIOPHYS_1D_CHANNELS];
    let mut scratch = Biophys1dScratch::default();
    fill_biophys_1d_features_strided(aa, &mut out, BIOPHYS_1D_CHANNELS, 0, &mut scratch);
    out
}
