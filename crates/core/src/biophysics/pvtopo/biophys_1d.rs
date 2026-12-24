//! Deterministic, Pure-Safe-Rust $O(L)$ 23-Channel 1D Biophysical & 3-Channel Partial-Missingness-Safe
//! PSSM Profile Feature Builder (`pvault_core::biophysics::pvtopo::biophys_1d`,
//! `INV-TOPO-V5-PROFILE-AND-MOTIF-FEATS-3`).
//!
//! Computes 23 strictly finite, strictly bounded (`[-1, 1]` or `[0, 1]`), length-invariant
//! per-residue biophysical channels directly from canonical `0..=20` amino acid tokens plus
//! 3 partial-missingness-safe, parity-balanced PSSM profile biophysical channels directly from
//! `[L, 22]` MSA profiles, matching `pvault/scripts/topo_train/biophys_1d.py` within `< 1e-6`
//! using `f64` intermediate accumulators and final `f32` casts.
//!
//! Peer-reviewed references:
//! - Hessa et al. (2007) *Nature* 450:1026-1030 (`L = 19` biological translocon $\Delta G_{\text{app}}$).
//! - Kyte & Doolittle (1982) *J. Mol. Biol.* 157(1):105-132 (hydropathy scale).
//! - Eisenberg et al. (1984) *J. Mol. Biol.* 179(1):125-142 (consensus hydrophobicity & $\mu_\alpha, \mu_\beta$).
//! - von Heijne (1986) *EMBO J.* 5:3021-3027; (1986) *NAR* 14:4683-4690; (1992) *J. Mol. Biol.* 225:487-494;
//!   Nilsson & von Heijne (1992) *FEBS Lett.* 299:243-246 (`+1` Proline SPase-I blocker).
//! - Claros & Vincens (1996) *Eur. J. Biochem.* 241:779-786; Fukasawa et al. (2015) *MCP* 14:1113-1126.
//! - Berks (1996) *Mol. Microbiol.* 22:393-404; Bendtsen et al. (2005) *BMC Bioinformatics* 6:167.
//! - Struyve et al. (1991) *J. Mol. Biol.* 218:141-148; Kutik et al. (2008) *Cell* 132:1011-1024.
//! - Munro & Pelham (1987) *Cell* 48:899-907; Jackson et al. (1990) *EMBO J.* 9:3153-3162 (`[KH]DEL`/`KKXX`).
//! - Neuberger et al. (2003) *J. Mol. Biol.* 328:567-579; Swinkels et al. (1991) *EMBO J.* 10:3255-3263 (`PTS1`/`PTS2`).
//! - Kosugi et al. (2009) *J. Biol. Chem.* 284:478-485; la Cour et al. (2004) *PEDS* 17:527-536 (`cNLS`/`NES`).
//! - Eisenhaber et al. (1998) *Protein Eng.* 11:1155-1161; Gíslason et al. (2021) *Bioinformatics* 37:3763-3769 (`NetGPI`).
//! - Tsirigos et al. (2015) *NAR* 43:W401-W407 (`TOPCONS2` / `BOCTOPUS2` profile biophysics).

use super::types::{PVTOPO_BIOPHYS_1D_CHANNELS, PVTOPO_MSA_CHANNELS, PVTOPO_PSSM_PROFILE_CHANNELS};
use crate::biophysics::composition::{HESSA_DG_MCAL, VON_HEIJNE_EUK_PSSM, VON_HEIJNE_PRO_PSSM};

/// Number of deterministic 1D biophysical feature channels appended to `PVTOPO05` inputs (`23`).
pub const BIOPHYS_1D_CHANNELS: usize = PVTOPO_BIOPHYS_1D_CHANNELS;
/// Number of partial-missingness-safe PSSM profile biophysical channels (`3`).
pub const PSSM_PROFILE_CHANNELS: usize = PVTOPO_PSSM_PROFILE_CHANNELS;

const AA_A: u8 = 0;
const AA_C: u8 = 1;
const AA_D: u8 = 2;
const AA_E: u8 = 3;
const AA_F: u8 = 4;
const AA_G: u8 = 5;
const AA_H: u8 = 6;
const AA_I: u8 = 7;
const AA_K: u8 = 8;
const AA_L: u8 = 9;
const AA_M: u8 = 10;
const AA_N: u8 = 11;
const AA_P: u8 = 12;
const AA_Q: u8 = 13;
const AA_R: u8 = 14;
const AA_S: u8 = 15;
const AA_T: u8 = 16;
const AA_V: u8 = 17;
const AA_W: u8 = 18;
const AA_Y: u8 = 19;

const HESSA_C0_F64: f64 = 0.270_45;
const HESSA_LEN_CORR_19_MCAL_F64: f64 = 3.0;
const PSSM_GAP_MAX: f64 = 1.0 - 1.0e-4;
const PSSM_MASS_MIN: f64 = 1.0e-4;

/// Kyte & Doolittle (1982) hydropathy index (`0..=19` canonical + `20` Unknown = `0.0`).
const KYTE_DOOLITTLE_21: [f64; 21] = [
    1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7,
    4.2, -0.9, -1.3, 0.0,
];

/// Eisenberg et al. (1984) Table I normalized consensus hydrophobicity (`0..=19` + `20` Unknown = `0.0`).
const EISENBERG_1984_21: [f64; 21] = [
    0.62, 0.29, -0.90, -0.74, 1.19, 0.48, -0.40, 1.38, -1.50, 1.06, 0.64, -0.78, 0.12, -0.85,
    -2.53, -0.18, -0.05, 1.08, 0.81, 0.26, 0.0,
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
const fn is_pts1_m3(aa: u8) -> bool {
    matches!(aa, AA_S | AA_A | AA_C)
}

#[inline]
const fn is_pts1_m2(aa: u8) -> bool {
    matches!(aa, AA_K | AA_R | AA_H)
}

#[inline]
const fn is_pts1_m1(aa: u8) -> bool {
    matches!(aa, AA_L | AA_M)
}

#[inline]
const fn is_pts2_p0(aa: u8) -> bool {
    matches!(aa, AA_R | AA_K)
}

#[inline]
const fn is_pts2_p1(aa: u8) -> bool {
    matches!(aa, AA_L | AA_V | AA_I | AA_Q)
}

#[inline]
const fn is_pts2_p7(aa: u8) -> bool {
    matches!(aa, AA_H | AA_Q)
}

#[inline]
const fn is_pts2_p8(aa: u8) -> bool {
    matches!(aa, AA_L | AA_A | AA_F)
}

#[inline]
const fn is_basic_kr(aa: u8) -> bool {
    matches!(aa, AA_K | AA_R)
}

#[inline]
const fn is_charged_krde(aa: u8) -> bool {
    matches!(aa, AA_K | AA_R | AA_D | AA_E)
}

#[inline]
const fn is_nes_hydro(aa: u8) -> bool {
    matches!(aa, AA_L | AA_I | AA_V | AA_F | AA_M)
}

#[inline]
const fn is_gpi_omega(aa: u8) -> bool {
    matches!(aa, AA_G | AA_A | AA_S | AA_N | AA_D | AA_C)
}

#[inline]
const fn is_gpi_omega_p2(aa: u8) -> bool {
    matches!(aa, AA_G | AA_A | AA_S | AA_T | AA_V | AA_D | AA_N)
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
        let lo4 = i.saturating_sub(4);
        let hi4 = (i + 5).min(n);
        dst[base + 1] = to_f32(((prefix[hi4] - prefix[lo4]) / usize_to_f64(hi4 - lo4)) / 4.5_f64);

        let lo9 = i.saturating_sub(9);
        let hi9 = (i + 10).min(n);
        dst[base + 2] = to_f32(((prefix[hi9] - prefix[lo9]) / usize_to_f64(hi9 - lo9)) / 4.5_f64);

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

fn fill_v4_motif_channels(aa: &[u8], dst: &mut [f32], stride: usize, col_off: usize) {
    let n = aa.len();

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

fn fill_er_and_pts_motifs(aa: &[u8], dst: &mut [f32], stride: usize, col_off: usize) {
    let n = aa.len();

    // Ch 18: C-term ER retention ([KH]DEL$ = 1.0, KKXX$ / KXKXX$ = 0.75)
    if n >= 4 {
        let a_m4 = aa[n - 4];
        let a_m3 = aa[n - 3];
        if (a_m4 == AA_K || a_m4 == AA_H) && a_m3 == AA_D && aa[n - 2] == AA_E && aa[n - 1] == AA_L
        {
            for i in (n - 4)..n {
                dst[i * stride + col_off + 18] = 1.0_f32;
            }
        }
        if a_m4 == AA_K && a_m3 == AA_K {
            for i in (n - 4)..n {
                let slot = &mut dst[i * stride + col_off + 18];
                *slot = slot.max(0.75_f32);
            }
        }
    }
    if n >= 5 && aa[n - 5] == AA_K && aa[n - 3] == AA_K {
        for i in (n - 5)..n {
            let slot = &mut dst[i * stride + col_off + 18];
            *slot = slot.max(0.75_f32);
        }
    }

    // Ch 19: Peroxisomal PTS1 ([SAC][KRH][LM]$ = 1.0) + N-term PTS2 ([RK][LVIQ]x{5}[HQ][LAF] = 0.75)
    if n >= 3 && is_pts1_m3(aa[n - 3]) && is_pts1_m2(aa[n - 2]) && is_pts1_m1(aa[n - 1]) {
        for i in (n - 3)..n {
            dst[i * stride + col_off + 19] = 1.0_f32;
        }
    }
    let pts2_limit = n.min(45).saturating_sub(8);
    for ii in 0..pts2_limit {
        if is_pts2_p0(aa[ii])
            && is_pts2_p1(aa[ii + 1])
            && is_pts2_p7(aa[ii + 7])
            && is_pts2_p8(aa[ii + 8])
        {
            for j in ii..(ii + 9) {
                let slot = &mut dst[j * stride + col_off + 19];
                *slot = slot.max(0.75_f32);
            }
        }
    }
}

fn fill_nls_nes_motif(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    nls: &mut Vec<f64>,
    nes: &mut Vec<f64>,
    cs_kr: &mut Vec<u32>,
) {
    let n = aa.len();
    nls.clear();
    nls.resize(n, 0.0_f64);
    nes.clear();
    nes.resize(n, 0.0_f64);

    if n >= 4 {
        // Monopartite cNLS: K[KR]x[KR] or [KR]{4}
        for ii in 0..=(n - 4) {
            let b0 = is_basic_kr(aa[ii]);
            let b1 = is_basic_kr(aa[ii + 1]);
            let b2 = is_basic_kr(aa[ii + 2]);
            let b3 = is_basic_kr(aa[ii + 3]);
            if (aa[ii] == AA_K && b1 && b3) || (b0 && b1 && b2 && b3) {
                for slot in &mut nls[ii..(ii + 4)] {
                    *slot = 1.0_f64;
                }
            }
        }
        // Bipartite cNLS: [KR]{2} x{10..12} (>=3 [KR] in 5 aa)
        if n >= 17 {
            cs_kr.clear();
            cs_kr.reserve(n + 1);
            cs_kr.push(0);
            let mut acc = 0u32;
            for &tok in aa {
                acc += u32::from(is_basic_kr(tok));
                cs_kr.push(acc);
            }
            for spacer in [10usize, 11, 12] {
                let span_len = 7 + spacer;
                if n < span_len {
                    continue;
                }
                for ii in 0..=(n - span_len) {
                    if is_basic_kr(aa[ii]) && is_basic_kr(aa[ii + 1]) {
                        let tail_s = ii + 2 + spacer;
                        if cs_kr[tail_s + 5] - cs_kr[tail_s] >= 3 {
                            for slot in &mut nls[ii..(ii + span_len)] {
                                *slot = slot.max(0.75_f64);
                            }
                        }
                    }
                }
            }
        }
    }

    if n >= 9 {
        for d1 in [3usize, 4] {
            for d2 in [3usize, 4] {
                let span = d1 + d2 + 2;
                if n <= span {
                    continue;
                }
                for ii in 0..(n - span) {
                    if is_nes_hydro(aa[ii])
                        && is_nes_hydro(aa[ii + d1])
                        && is_nes_hydro(aa[ii + d1 + d2])
                        && is_nes_hydro(aa[ii + span])
                    {
                        let leu_cnt = u8::from(aa[ii] == AA_L)
                            + u8::from(aa[ii + d1] == AA_L)
                            + u8::from(aa[ii + d1 + d2] == AA_L)
                            + u8::from(aa[ii + span] == AA_L);
                        if leu_cnt >= 2 {
                            for slot in &mut nes[ii..=(ii + span)] {
                                *slot = slot.max(0.75_f64);
                            }
                        }
                    }
                }
            }
        }
    }

    for i in 0..n {
        dst[i * stride + col_off + 20] = to_f32((nls[i] - nes[i]).clamp(-1.0_f64, 1.0_f64));
    }
}

fn fill_gpi_and_pro_blocker_motifs(aa: &[u8], dst: &mut [f32], stride: usize, col_off: usize) {
    let n = aa.len();

    // Ch 21: C-term GPI-anchor omega-site + hydrophobic C-tail (active strictly on C-term 35 aa, n >= 20)
    if n >= 20 {
        let tail_s = n - 15;
        let tail_aa = &aa[tail_s..n];
        let n_chg = tail_aa.iter().filter(|&&t| is_charged_krde(t)).count();
        if n_chg <= 1 {
            let kd_sum: f64 = tail_aa
                .iter()
                .map(|&t| KYTE_DOOLITTLE_21[usize::from(t)])
                .sum();
            let kd_tail = kd_sum / 15.0_f64;
            let tail_score = ((kd_tail - 1.0_f64) / 2.5_f64).clamp(0.0_f64, 1.0_f64);
            if tail_score > 0.0_f64 {
                let half_tail = to_f32(0.5_f64 * tail_score);
                for i in tail_s..n {
                    dst[i * stride + col_off + 21] = half_tail;
                }
                let omega_lo = n.saturating_sub(35);
                let omega_hi = tail_s.min(n - 2);
                let full_tail = to_f32(tail_score);
                for i in omega_lo..omega_hi {
                    if is_gpi_omega(aa[i]) && is_gpi_omega_p2(aa[i + 2]) {
                        let slot = &mut dst[i * stride + col_off + 21];
                        *slot = slot.max(full_tail);
                    }
                }
            }
        }
    }

    // Ch 22: SPase-I +1 Proline blocker (seq[t+1] == 'P')
    if n >= 2 {
        for i in 0..(n - 1) {
            if aa[i + 1] == AA_P {
                dst[i * stride + col_off + 22] = 1.0_f32;
            }
        }
    }
}

/// Reusable `f64` prefix-sum and PSSM scratch arenas for zero-churn `biophys_1d` + PSSM computation.
#[derive(Clone, Debug, Default)]
pub struct Biophys1dScratch {
    aa_u8: Vec<u8>,
    prefix_a: Vec<f64>,
    prefix_b: Vec<f64>,
    prefix_c: Vec<f64>,
    prefix_u32_a: Vec<u32>,
    prefix_u32_b: Vec<u32>,
    valid_col: Vec<u8>,
    pssm_hessa_half: Vec<f64>,
}

impl Biophys1dScratch {
    /// Releases oversized internal buffers beyond `max_retained_len` residues.
    pub fn shrink_if_oversized(&mut self, max_retained_len: usize) {
        if self.aa_u8.capacity() > max_retained_len {
            self.aa_u8.clear();
            self.aa_u8.shrink_to_fit();
        }
        if self.valid_col.capacity() > max_retained_len {
            self.valid_col.clear();
            self.valid_col.shrink_to_fit();
        }
        let p_cap = max_retained_len.saturating_add(1);
        for buf in [&mut self.prefix_a, &mut self.prefix_b, &mut self.prefix_c] {
            if buf.capacity() > p_cap {
                buf.clear();
                buf.shrink_to_fit();
            }
        }
        for buf in [&mut self.prefix_u32_a, &mut self.prefix_u32_b] {
            if buf.capacity() > p_cap {
                buf.clear();
                buf.shrink_to_fit();
            }
        }
        let half_cap = max_retained_len.saturating_mul(10);
        if self.pssm_hessa_half.capacity() > half_cap {
            self.pssm_hessa_half.clear();
            self.pssm_hessa_half.shrink_to_fit();
        }
    }

    /// Borrows the internal reusable `aa_u8` buffer.
    #[inline]
    pub(crate) fn aa_buf_mut(&mut self) -> &mut Vec<u8> {
        &mut self.aa_u8
    }

    /// Borrows `prefix_a` for reusable `f64` prefix sums (e.g., `motif_span` window search).
    #[inline]
    pub(crate) fn f64_prefix_buf_mut(&mut self) -> &mut Vec<f64> {
        &mut self.prefix_a
    }
}

struct BiophysArenas<'a> {
    a: &'a mut Vec<f64>,
    b: &'a mut Vec<f64>,
    c: &'a mut Vec<f64>,
    u32_buf: &'a mut Vec<u32>,
}

/// Populates all 23 deterministic 1D biophysical feature channels for `aa` (`0..=20`) into
/// `dst[i * stride + col_off .. i * stride + col_off + 23]`.
pub fn fill_biophys_1d_features_strided(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    scratch: &mut Biophys1dScratch,
) {
    let mut arenas = BiophysArenas {
        a: &mut scratch.prefix_a,
        b: &mut scratch.prefix_b,
        c: &mut scratch.prefix_c,
        u32_buf: &mut scratch.prefix_u32_a,
    };
    fill_biophys_1d_with_arenas(aa, dst, stride, col_off, &mut arenas);
}

/// Zero-allocation variant reading `scratch.aa_u8` directly via disjoint field borrows.
pub(crate) fn fill_biophys_1d_from_scratch_aa(
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    scratch: &mut Biophys1dScratch,
) {
    let mut arenas = BiophysArenas {
        a: &mut scratch.prefix_a,
        b: &mut scratch.prefix_b,
        c: &mut scratch.prefix_c,
        u32_buf: &mut scratch.prefix_u32_a,
    };
    fill_biophys_1d_with_arenas(&scratch.aa_u8, dst, stride, col_off, &mut arenas);
}

fn fill_biophys_1d_with_arenas(
    aa: &[u8],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    arenas: &mut BiophysArenas<'_>,
) {
    if aa.is_empty() {
        return;
    }
    debug_assert!(col_off + BIOPHYS_1D_CHANNELS <= stride);
    debug_assert!(dst.len() >= aa.len() * stride);

    fill_hessa_channel(aa, dst, stride, col_off);
    fill_kd_and_charge_window_channels(aa, dst, stride, col_off, arenas.a);
    fill_eisenberg_moment_channels(aa, dst, stride, col_off, arenas.a, arenas.b, arenas.c);
    fill_charge_ema_channels(aa, dst, stride, col_off);
    fill_v4_motif_channels(aa, dst, stride, col_off);
    fill_er_and_pts_motifs(aa, dst, stride, col_off);
    fill_nls_nes_motif(aa, dst, stride, col_off, arenas.a, arenas.b, arenas.u32_buf);
    fill_gpi_and_pro_blocker_motifs(aa, dst, stride, col_off);
}

/// Standalone convenience helper computing flat `[L * 23]` `f32` biophysical features.
#[must_use]
pub fn compute_biophys_1d_features(aa: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0_f32; aa.len() * BIOPHYS_1D_CHANNELS];
    let mut scratch = Biophys1dScratch::default();
    fill_biophys_1d_features_strided(aa, &mut out, BIOPHYS_1D_CHANNELS, 0, &mut scratch);
    out
}

fn prepare_pssm_prefixes(
    msa_profile_f32: &[f32],
    has_msa_col: &[bool],
    scratch: &mut Biophys1dScratch,
) -> bool {
    let n = has_msa_col.len();
    scratch.valid_col.clear();
    scratch.valid_col.resize(n, 0);
    scratch.pssm_hessa_half.clear();
    scratch.pssm_hessa_half.resize(n * 10, 0.0_f64);
    scratch.prefix_a.clear();
    scratch.prefix_b.clear();
    scratch.prefix_c.clear();
    scratch.prefix_u32_a.clear();
    scratch.prefix_u32_b.clear();
    scratch.prefix_a.reserve(n + 1);
    scratch.prefix_b.reserve(n + 1);
    scratch.prefix_c.reserve(n + 1);
    scratch.prefix_u32_a.reserve(n + 1);
    scratch.prefix_u32_b.reserve(n + 1);
    scratch.prefix_a.push(0.0_f64);
    scratch.prefix_b.push(0.0_f64);
    scratch.prefix_c.push(0.0_f64);
    scratch.prefix_u32_a.push(0);
    scratch.prefix_u32_b.push(0);

    let mut any_valid = false;
    let mut even_sum = 0.0_f64;
    let mut odd_sum = 0.0_f64;
    let mut ent_sum = 0.0_f64;
    let mut even_cnt = 0u32;
    let mut odd_cnt = 0u32;

    for j in 0..n {
        if has_msa_col[j] {
            let row = &msa_profile_f32[j * PVTOPO_MSA_CHANNELS..(j + 1) * PVTOPO_MSA_CHANNELS];
            let gap_frac = f64::from(row[20]);
            let ent = f64::from(row[21]);
            if gap_frac.is_finite() && gap_frac < PSSM_GAP_MAX && ent.is_finite() {
                let mut p_clean = [0.0_f64; 20];
                let mut aa_mass = 0.0_f64;
                for a in 0..20 {
                    let v = f64::from(row[a]);
                    if v.is_finite() && v > 0.0_f64 {
                        p_clean[a] = v;
                        aa_mass += v;
                    }
                }
                if aa_mass >= PSSM_MASS_MIN {
                    any_valid = true;
                    scratch.valid_col[j] = 1;
                    ent_sum += ent;
                    let inv_mass = 1.0_f64 / aa_mass;
                    let mut h_bar = 0.0_f64;
                    for a in 0..20 {
                        let ph = p_clean[a] * inv_mass;
                        p_clean[a] = ph;
                        h_bar += ph * EISENBERG_1984_21[a];
                    }
                    if (j & 1) == 0 {
                        even_cnt += 1;
                        even_sum += h_bar;
                    } else {
                        odd_cnt += 1;
                        odd_sum += h_bar;
                    }
                    let half_dst = &mut scratch.pssm_hessa_half[j * 10..(j + 1) * 10];
                    for (k, slot) in half_dst.iter_mut().enumerate() {
                        let lut_row = &HESSA_DG_MCAL[0][k];
                        let mut dot = 0.0_f64;
                        for (a, &ph) in p_clean.iter().enumerate() {
                            dot += ph * f64::from(lut_row[a]);
                        }
                        *slot = dot;
                    }
                }
            }
        }
        scratch.prefix_a.push(even_sum);
        scratch.prefix_b.push(odd_sum);
        scratch.prefix_c.push(ent_sum);
        scratch.prefix_u32_a.push(even_cnt);
        scratch.prefix_u32_b.push(odd_cnt);
    }
    any_valid
}

/// Populates the 3 partial-missingness-safe, parity-balanced $O(L)$ PSSM profile channels into
/// `dst[i * stride + col_off .. i * stride + col_off + 3]` (`INV-TOPO-V5-PROFILE-AND-MOTIF-FEATS-3`),
/// reading MSA slices from `msa_profile_f32` (`[L * 22]`) gated by `has_msa_col` (`[L]`).
///
/// Caller guarantees `dst` target columns are zero-initialized and `msa_profile_f32.len() == has_msa_col.len() * 22`.
pub fn fill_pssm_profile_features_strided(
    msa_profile_f32: &[f32],
    has_msa_col: &[bool],
    dst: &mut [f32],
    stride: usize,
    col_off: usize,
    scratch: &mut Biophys1dScratch,
) {
    let n = has_msa_col.len();
    if n == 0 {
        return;
    }
    debug_assert_eq!(msa_profile_f32.len(), n * PVTOPO_MSA_CHANNELS);
    debug_assert!(col_off + PSSM_PROFILE_CHANNELS <= stride);
    debug_assert!(dst.len() >= n * stride);

    if !prepare_pssm_prefixes(msa_profile_f32, has_msa_col, scratch) {
        return;
    }

    for i in 0..n {
        let base = i * stride + col_off;
        if scratch.valid_col[i] != 0 {
            let lo19 = i.saturating_sub(9);
            let hi19 = (i + 10).min(n);
            let n_valid19 = (scratch.prefix_u32_a[hi19] - scratch.prefix_u32_a[lo19])
                + (scratch.prefix_u32_b[hi19] - scratch.prefix_u32_b[lo19]);
            if n_valid19 >= 10 {
                let mut dg_sum = 0.0_f64;
                let mut dg_sin = 0.0_f64;
                let mut dg_cos = 0.0_f64;
                for j in lo19..hi19 {
                    if scratch.valid_col[j] == 0 {
                        continue;
                    }
                    let k = (j + 9) - i;
                    let k_sym = if k <= 9 { k } else { 18 - k };
                    let v = scratch.pssm_hessa_half[j * 10 + k_sym];
                    let m18 = k % 18;
                    dg_sum += v;
                    dg_sin += v * SIN_100_PERIOD18[m18];
                    dg_cos += v * COS_100_PERIOD18[m18];
                }
                let scale = 19.0_f64 / f64::from(n_valid19);
                let dg_mcal = (dg_sum + HESSA_C0_F64 * dg_sin.hypot(dg_cos)) * scale
                    + HESSA_LEN_CORR_19_MCAL_F64;
                dst[base] = to_f32((-(dg_mcal * 1.0e-3_f64) / 5.0_f64).tanh());
            }

            let lo9 = i.saturating_sub(4);
            let hi9 = (i + 5).min(n);
            let n_even = scratch.prefix_u32_a[hi9] - scratch.prefix_u32_a[lo9];
            let n_odd = scratch.prefix_u32_b[hi9] - scratch.prefix_u32_b[lo9];
            if n_even >= 2 && n_odd >= 2 {
                let mean_even = (scratch.prefix_a[hi9] - scratch.prefix_a[lo9]) / f64::from(n_even);
                let mean_odd = (scratch.prefix_b[hi9] - scratch.prefix_b[lo9]) / f64::from(n_odd);
                dst[base + 1] = to_f32(((mean_even - mean_odd).abs() / 3.0_f64).min(1.0_f64));
            }
        }

        let left_lo = i.saturating_sub(8);
        let right_hi = (i + 8).min(n);
        let n_left = (scratch.prefix_u32_a[i] - scratch.prefix_u32_a[left_lo])
            + (scratch.prefix_u32_b[i] - scratch.prefix_u32_b[left_lo]);
        let n_right = (scratch.prefix_u32_a[right_hi] - scratch.prefix_u32_a[i])
            + (scratch.prefix_u32_b[right_hi] - scratch.prefix_u32_b[i]);
        if n_left >= 4 && n_right >= 4 {
            let mean_left = (scratch.prefix_c[i] - scratch.prefix_c[left_lo]) / f64::from(n_left);
            let mean_right =
                (scratch.prefix_c[right_hi] - scratch.prefix_c[i]) / f64::from(n_right);
            dst[base + 2] = to_f32((mean_right - mean_left).clamp(-1.0_f64, 1.0_f64));
        }
    }
}

/// Standalone convenience helper computing flat `[L * 3]` `f32` PSSM profile biophysics channels.
#[must_use]
pub fn compute_pssm_profile_features(msa_profile_f32: &[f32], has_msa_col: &[bool]) -> Vec<f32> {
    let mut out = vec![0.0_f32; has_msa_col.len() * PSSM_PROFILE_CHANNELS];
    let mut scratch = Biophys1dScratch::default();
    fill_pssm_profile_features_strided(
        msa_profile_f32,
        has_msa_col,
        &mut out,
        PSSM_PROFILE_CHANNELS,
        0,
        &mut scratch,
    );
    out
}
