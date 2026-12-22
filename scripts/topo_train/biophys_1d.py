# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic, pure-Rust-portable O(L) 1D biophysical feature channels from aa_u8 (0..=20).

All 18 channels are strictly finite float32, strictly bounded ([-1, 1] or [0, 1]), strictly
length-invariant (zero padding leakage), and aligned bit-for-bit with pvault-core lookup tables
(canonical Residue ordering 0..19 = A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y; 20 = Unknown X).

Peer-reviewed references:
- Hessa, T. et al. (2007) Nature 450:1026-1030 (L=19 biological translocon insertion dG_app).
- Kyte, J. & Doolittle, R. F. (1982) J. Mol. Biol. 157(1):105-132 (hydropathy index).
- Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982) Nature 299:371-374;
  Eisenberg, D., Schwarz, E., Komaromy, M., & Wall, R. (1984) J. Mol. Biol. 179(1):125-142
  (normalized consensus hydrophobicity scale & alpha/beta hydrophobic moments).
- von Heijne, G. (1986) EMBO J. 5(11):3021-3027; (1986) NAR 14(11):4683-4690;
  (1992) J. Mol. Biol. 225:487-494 (positive-inside rule & [-3, -1, +1] SPase-I cleavage).
- Claros, M. G. & Vincens, P. (1996) Eur. J. Biochem. 241:779-786; Fukasawa, Y. et al. (2015)
  Mol. Cell. Proteomics 14(4):1113-1126 (mitochondrial targeting peptide composition).
- Berks, B. C. (1996) Mol. Microbiol. 22(3):393-404; Bendtsen, J. D. et al. (2005)
  BMC Bioinformatics 6:167 (TatP obligate twin-arginine [ST]-R-R-x-[FLIVM] motif).
- Struyve, M. et al. (1991) J. Mol. Biol. 218:141-148; Kutik, S. et al. (2008) Cell 132:1011-1024
  (C-terminal outer-membrane BAM beta-signal).
"""

from __future__ import annotations

import math

import numpy as np

from .constants import BIOPHYS_1D_CHANNELS, UNKNOWN_AA_U8

# Canonical amino acid indices (0..=19 = A..Y, 20 = Unknown) matching pvault-core::types::Residue.
AA_A, AA_C, AA_D, AA_E, AA_F = 0, 1, 2, 3, 4
AA_G, AA_H, AA_I, AA_K, AA_L = 5, 6, 7, 8, 9
AA_M, AA_N, AA_P, AA_Q, AA_R = 10, 11, 12, 13, 14
AA_S, AA_T, AA_V, AA_W, AA_Y = 15, 16, 17, 18, 19
AA_X = UNKNOWN_AA_U8

BIOPHYS_1D_CHANNEL_NAMES: tuple[str, ...] = (
    "hessa_dg_norm",
    "kd_w9_norm",
    "kd_w19_norm",
    "kd_grad_10_norm",
    "eisenberg_mu_alpha_100",
    "eisenberg_mu_beta_180",
    "net_charge_w15",
    "net_charge_w45",
    "charge_ema_fwd_40",
    "charge_ema_bwd_40",
    "charge_ema_fwd_120",
    "charge_ema_bwd_120",
    "mtp_comp_w15",
    "axa_cleave_exact",
    "von_heijne_cleave_score",
    "lipobox_spii_motif",
    "tat_rr_motif",
    "cterm_beta_signal",
)
assert len(BIOPHYS_1D_CHANNEL_NAMES) == BIOPHYS_1D_CHANNELS

# ---------------------------------------------------------------------------
# Exact Lookup Tables Matching pvault-core
# ---------------------------------------------------------------------------

# Kyte & Doolittle (1982) hydropathy index (0..19 canonical + 20 Unknown = 0.0).
KYTE_DOOLITTLE_21 = np.array(
    [
        1.8,   # A (0)
        2.5,   # C (1)
        -3.5,  # D (2)
        -3.5,  # E (3)
        2.8,   # F (4)
        -0.4,  # G (5)
        -3.2,  # H (6)
        4.5,   # I (7)
        -3.9,  # K (8)
        3.8,   # L (9)
        1.9,   # M (10)
        -3.5,  # N (11)
        -1.6,  # P (12)
        -3.5,  # Q (13)
        -4.5,  # R (14)
        -0.8,  # S (15)
        -0.7,  # T (16)
        4.2,   # V (17)
        -0.9,  # W (18)
        -1.3,  # Y (19)
        0.0,   # X (20)
    ],
    dtype=np.float64,
)

# Eisenberg et al. (1984) Table I normalized consensus hydrophobicity scale (0..19 + 20 = 0.0).
EISENBERG_1984_21 = np.array(
    [
        0.62,   # A (0)
        0.29,   # C (1)
        -0.90,  # D (2)
        -0.74,  # E (3)
        1.19,   # F (4)
        0.48,   # G (5)
        -0.40,  # H (6)
        1.38,   # I (7)
        -1.50,  # K (8)
        1.06,   # L (9)
        0.64,   # M (10)
        -0.78,  # N (11)
        0.12,   # P (12)
        -0.85,  # Q (13)
        -2.53,  # R (14)
        -0.18,  # S (15)
        -0.05,  # T (16)
        1.08,   # V (17)
        0.81,   # W (18)
        0.26,   # Y (19)
        0.0,    # X (20)
    ],
    dtype=np.float64,
)

# Exact Hessa et al. (2007) L=19 position-dependent dG_mcal[k][aa] matching
# pvault-core::biophysics::composition::topology_luts::HESSA_DG_MCAL[0]
# (columns 0..20 = canonical A..Y; column 20 = Rust column 25 = X).
HESSA_C0 = 0.27045
HESSA_LEN_CORR_19_MCAL = 3.0

_HESSA_HALF_10 = (
    (22, 0, 443, 688, -255, 328, 627, -106, 315, -353, 0, 628, 481, 538, 26, 374, 42, 0, -240, -110, 147),
    (32, 0, 594, 801, -259, 356, 718, -144, 457, -368, 0, 734, 571, 651, 62, 427, 72, 0, -355, -191, 200),
    (44, -1, 770, 916, -263, 382, 810, -189, 634, -381, -1, 844, 664, 770, 134, 480, 114, -2, -419, -197, 262),
    (58, -2, 964, 1029, -267, 406, 899, -239, 842, -393, -2, 951, 756, 891, 261, 531, 171, -7, -389, -99, 332),
    (74, -6, 1165, 1135, -270, 428, 982, -292, 1071, -404, -7, 1053, 845, 1008, 459, 578, 241, -21, -266, 78, 405),
    (90, -16, 1361, 1230, -272, 446, 1055, -344, 1303, -412, -16, 1144, 925, 1115, 727, 620, 320, -51, -95, 275, 476),
    (104, -31, 1536, 1310, -274, 461, 1116, -390, 1519, -419, -32, 1221, 992, 1206, 1040, 655, 398, -101, 67, 437, 540),
    (116, -51, 1674, 1370, -276, 472, 1162, -428, 1694, -424, -52, 1278, 1043, 1275, 1344, 681, 465, -165, 184, 544, 591),
    (124, -69, 1763, 1407, -276, 479, 1190, -451, 1809, -427, -70, 1314, 1075, 1319, 1567, 697, 510, -222, 249, 599, 624),
    (127, -77, 1794, 1419, -277, 481, 1200, -460, 1849, -428, -77, 1327, 1086, 1334, 1649, 702, 527, -245, 269, 615, 635),
)
HESSA_DG_19_MCAL = np.array(
    list(_HESSA_HALF_10) + list(reversed(_HESSA_HALF_10[:-1])),
    dtype=np.float64,
)
assert HESSA_DG_19_MCAL.shape == (19, 21)

# Exact period-18 trig LUTs for 100 deg alpha-helical pitch (18 * 100 deg == 1800 deg == 5 * 360 deg).
_PERIOD18_RAD = np.arange(18, dtype=np.float64) * (100.0 * math.pi / 180.0)
COS_100_PERIOD18 = np.cos(_PERIOD18_RAD)
SIN_100_PERIOD18 = np.sin(_PERIOD18_RAD)

# Matching pvault-core HESSA_SIN_100[0..19] & HESSA_COS_100[0..19].
HESSA_SIN_100_19 = np.sin(np.arange(19, dtype=np.float64) * (100.0 * math.pi / 180.0))
HESSA_COS_100_19 = np.cos(np.arange(19, dtype=np.float64) * (100.0 * math.pi / 180.0))

# Net basicity: +1 for K/R, -1 for D/E, 0 otherwise.
NET_CHARGE_21 = np.zeros(21, dtype=np.float64)
NET_CHARGE_21[AA_K] = 1.0
NET_CHARGE_21[AA_R] = 1.0
NET_CHARGE_21[AA_D] = -1.0
NET_CHARGE_21[AA_E] = -1.0

# mTP compositional signature: +1 for R/S/L, -1 for D/E, 0 otherwise.
MTP_COMP_21 = np.zeros(21, dtype=np.float64)
MTP_COMP_21[AA_R] = 1.0
MTP_COMP_21[AA_S] = 1.0
MTP_COMP_21[AA_L] = 1.0
MTP_COMP_21[AA_D] = -1.0
MTP_COMP_21[AA_E] = -1.0

# Kingdom-neutral mean of pvault-core VON_HEIJNE_EUK_PSSM and VON_HEIJNE_PRO_PSSM
# rows 10 (-3), 12 (-1), and 13 (+1), indexed by 0..19 canonical + 20 Unknown.
_VH_EUK_M3 = np.array(
    [12, 14, -40, -40, -40, -9, -40, 3, -40, -4, -40, -40, -40, -40, -40, 7, 6, 11, -40, -40, -20],
    dtype=np.float64,
)
_VH_PRO_M3 = np.array(
    [20, -40, -40, -40, -40, -40, -40, -40, -40, -9, -40, -40, -40, -40, -40, 6, 3, 2, -40, -40, -20],
    dtype=np.float64,
)
_VH_EUK_M1 = np.array(
    [17, 7, -40, -40, -40, 12, -40, -40, -40, -24, -40, -40, -9, -7, -40, 6, -5, -40, -40, -40, -20],
    dtype=np.float64,
)
_VH_PRO_M1 = np.array(
    [22, -40, -40, -40, -40, -3, -40, -40, -40, -40, -40, -40, -40, -40, -40, -3, -8, -40, -40, -40, -20],
    dtype=np.float64,
)
_VH_EUK_P1 = np.array(
    [2, 6, 1, 3, 1, -2, 2, 1, 0, -4, -10, -6, -40, 11, 5, 3, -12, -3, 1, -17, -20],
    dtype=np.float64,
)
_VH_PRO_P1 = np.array(
    [17, -36, 0, 6, -3, -9, 2, -36, 2, -36, -36, -5, -40, -36, -5, -36, -8, -2, 9, -36, -20],
    dtype=np.float64,
)

VON_HEIJNE_MEAN_M3 = 0.5 * (_VH_EUK_M3 + _VH_PRO_M3)
VON_HEIJNE_MEAN_M1 = 0.5 * (_VH_EUK_M1 + _VH_PRO_M1)
VON_HEIJNE_MEAN_P1 = 0.5 * (_VH_EUK_P1 + _VH_PRO_P1)

# Boolean lookup tables for exact local motif indicators (length 21).
_AXA_P3_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_A, AA_G, AA_S, AA_V, AA_T, AA_I, AA_L):
    _AXA_P3_MASK[_aa] = True

_AXA_P1_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_A, AA_G, AA_S, AA_T, AA_C):
    _AXA_P1_MASK[_aa] = True

_LIPO_M3_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_L, AA_V, AA_I):
    _LIPO_M3_MASK[_aa] = True

_LIPO_M2_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_A, AA_S, AA_T, AA_V, AA_I):
    _LIPO_M2_MASK[_aa] = True

_LIPO_M1_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_G, AA_A, AA_S):
    _LIPO_M1_MASK[_aa] = True

_TAT_PRE_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_S, AA_T):
    _TAT_PRE_MASK[_aa] = True

_TAT_HYDRO_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_F, AA_L, AA_I, AA_V, AA_M):
    _TAT_HYDRO_MASK[_aa] = True

_BETA_AROM_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_Y, AA_W, AA_F, AA_L):
    _BETA_AROM_MASK[_aa] = True

_EMA_GAMMA_40 = math.exp(-1.0 / 40.0)
_EMA_GAMMA_120 = math.exp(-1.0 / 120.0)


def _centered_window_mean(values: np.ndarray, half_window: int) -> np.ndarray:
    """Exact O(L) centered sliding-window mean over [max(0, i-hw)..min(L, i+hw+1))."""
    n = int(values.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(values, out=cs[1:])
    idx = np.arange(n, dtype=np.intp)
    lo = np.maximum(idx - half_window, 0)
    hi = np.minimum(idx + half_window + 1, n)
    return np.asarray((cs[hi] - cs[lo]) / (hi - lo), dtype=np.float64)


def _compute_hessa_dg_norm(aa: np.ndarray) -> np.ndarray:
    """Exact Hessa et al. (2007) L=19 dG_app mapped via tanh(-dG_kcal / 5.0) in (-1, 1)."""
    n = int(aa.size)
    dg_kcal = np.empty(n, dtype=np.float64)

    if n >= 19:
        # Vectorized interior windows [s..s+19) centered at i = s + 9 (9 <= i <= n - 10).
        win = np.lib.stride_tricks.sliding_window_view(aa, 19)  # [n - 18, 19]
        vals = HESSA_DG_19_MCAL[np.arange(19)[None, :], win]  # [n - 18, 19]
        dg_sum = vals.sum(axis=1)
        dg_sin = vals @ HESSA_SIN_100_19
        dg_cos = vals @ HESSA_COS_100_19
        dg_kcal[9 : n - 9] = (
            dg_sum + HESSA_C0 * np.hypot(dg_sin, dg_cos) + HESSA_LEN_CORR_19_MCAL
        ) * 1.0e-3
        edge_indices = list(range(0, 9)) + list(range(n - 9, n))
    else:
        edge_indices = list(range(n))

    # Boundary / short-chain positions: exact overlapping slice of the 19-aa profile scaled by 19/w.
    for i in edge_indices:
        a = max(0, i - 9)
        b = min(n, i + 10)
        k_start = a - (i - 9)
        w = b - a
        scale = 19.0 / float(w)
        dg_sum_e = 0.0
        dg_sin_e = 0.0
        dg_cos_e = 0.0
        for offset in range(w):
            k = k_start + offset
            v = float(HESSA_DG_19_MCAL[k, int(aa[a + offset])])
            dg_sum_e += v
            dg_sin_e += v * float(HESSA_SIN_100_19[k])
            dg_cos_e += v * float(HESSA_COS_100_19[k])
        dg_mcal = (dg_sum_e + HESSA_C0 * math.hypot(dg_sin_e, dg_cos_e)) * scale + HESSA_LEN_CORR_19_MCAL
        dg_kcal[i] = dg_mcal * 1.0e-3

    return np.tanh(-dg_kcal / 5.0)


def _compute_kd_step_gradient(kd: np.ndarray) -> np.ndarray:
    """Local step gradient (mean(KD[i+1..i+11]) - mean(KD[i-9..i+1])) / 9.0 in [-1, 1]."""
    n = int(kd.size)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(kd, out=cs[1:])
    idx = np.arange(n, dtype=np.intp)
    left_lo = np.maximum(idx - 9, 0)
    left_hi = idx + 1
    left_mean = (cs[left_hi] - cs[left_lo]) / (left_hi - left_lo)

    right_lo = np.minimum(idx + 1, n)
    right_hi = np.minimum(idx + 11, n)
    right_cnt = right_hi - right_lo
    grad = np.zeros(n, dtype=np.float64)
    valid = right_cnt > 0
    grad[valid] = ((cs[right_hi[valid]] - cs[right_lo[valid]]) / right_cnt[valid] - left_mean[valid]) / 9.0
    return np.clip(grad, -1.0, 1.0)


def _compute_eisenberg_moments(aa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """O(L) Eisenberg (1984) 100 deg (W=15) and 180 deg (W=9) hydrophobic moments in [0, 1]."""
    n = int(aa.size)
    h = EISENBERG_1984_21[aa]
    idx = np.arange(n, dtype=np.intp)
    mod18 = idx % 18

    # 100 deg alpha-helical moment via period-18 exact LUT + f64 prefix sums.
    cs_cos = np.empty(n + 1, dtype=np.float64)
    cs_sin = np.empty(n + 1, dtype=np.float64)
    cs_cos[0] = 0.0
    cs_sin[0] = 0.0
    np.cumsum(h * COS_100_PERIOD18[mod18], out=cs_cos[1:])
    np.cumsum(h * SIN_100_PERIOD18[mod18], out=cs_sin[1:])

    lo15 = np.maximum(idx - 7, 0)
    hi15 = np.minimum(idx + 8, n)
    w15 = (hi15 - lo15).astype(np.float64)
    mu_alpha = np.hypot(cs_cos[hi15] - cs_cos[lo15], cs_sin[hi15] - cs_sin[lo15]) / w15
    mu_alpha_norm = np.minimum(mu_alpha / 1.5, 1.0)

    # 180 deg beta-strand alternating moment via alternating-sign f64 prefix sum.
    signs = np.where((idx & 1) == 0, 1.0, -1.0)
    cs_alt = np.empty(n + 1, dtype=np.float64)
    cs_alt[0] = 0.0
    np.cumsum(h * signs, out=cs_alt[1:])

    lo9 = np.maximum(idx - 4, 0)
    hi9 = np.minimum(idx + 5, n)
    w9 = (hi9 - lo9).astype(np.float64)
    mu_beta = np.abs(cs_alt[hi9] - cs_alt[lo9]) / w9
    mu_beta_norm = np.minimum(mu_beta / 1.5, 1.0)
    return mu_alpha_norm, mu_beta_norm


def _compute_bidirectional_charge_emas(
    charge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bias-corrected causal & anti-causal O(L) charge EMAs at tau=40 and tau=120 in [-1, 1]."""
    n = int(charge.size)
    q_list = charge.tolist()
    g40 = _EMA_GAMMA_40
    g120 = _EMA_GAMMA_120

    fwd40 = [0.0] * n
    fwd120 = [0.0] * n
    n40 = 0.0
    d40 = 0.0
    n120 = 0.0
    d120 = 0.0
    for i in range(n):
        qi = q_list[i]
        n40 = g40 * n40 + qi
        d40 = g40 * d40 + 1.0
        fwd40[i] = n40 / d40
        n120 = g120 * n120 + qi
        d120 = g120 * d120 + 1.0
        fwd120[i] = n120 / d120

    bwd40 = [0.0] * n
    bwd120 = [0.0] * n
    n40 = 0.0
    d40 = 0.0
    n120 = 0.0
    d120 = 0.0
    for i in range(n - 1, -1, -1):
        qi = q_list[i]
        n40 = g40 * n40 + qi
        d40 = g40 * d40 + 1.0
        bwd40[i] = n40 / d40
        n120 = g120 * n120 + qi
        d120 = g120 * d120 + 1.0
        bwd120[i] = n120 / d120

    return (
        np.asarray(fwd40, dtype=np.float64),
        np.asarray(bwd40, dtype=np.float64),
        np.asarray(fwd120, dtype=np.float64),
        np.asarray(bwd120, dtype=np.float64),
    )


def _compute_motif_channels(
    aa: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes (axa_exact, vh_cleave_score, lipobox, tat_rr, cterm_beta_signal)."""
    n = int(aa.size)
    axa = np.zeros(n, dtype=np.float64)
    vh_score = np.zeros(n, dtype=np.float64)
    if n >= 4:
        p3 = aa[:-3]   # i - 2
        p1 = aa[2:-1]  # i
        p1p = aa[3:]   # i + 1
        axa[2:-1] = (
            _AXA_P3_MASK[p3] & _AXA_P1_MASK[p1] & (p1p != AA_P)
        ).astype(np.float64)
        raw_vh = VON_HEIJNE_MEAN_M3[p3] + VON_HEIJNE_MEAN_M1[p1] + VON_HEIJNE_MEAN_P1[p1p]
        vh_score[2:-1] = np.tanh(raw_vh / 40.0)

    # Prokaryotic Lipobox [LVI][ASTVI][GAS]C: 1.0 at +1 Cys (i), 0.5 at P3..P1 (i-3..i-1).
    lipobox = np.zeros(n, dtype=np.float64)
    if n >= 4:
        lipo_hit = (
            _LIPO_M3_MASK[aa[:-3]]
            & _LIPO_M2_MASK[aa[1:-2]]
            & _LIPO_M1_MASK[aa[2:-1]]
            & (aa[3:] == AA_C)
        )
        if np.any(lipo_hit):
            for idx_hit in np.flatnonzero(lipo_hit):
                c_pos = int(idx_hit) + 3
                lipobox[c_pos - 3 : c_pos] = np.maximum(lipobox[c_pos - 3 : c_pos], 0.5)
                lipobox[c_pos] = 1.0

    # Canonical obligate twin-arginine Tat motif:
    # - 0.5 on any R-R dinucleotide [i..i+2)
    # - 1.0 on 4-mer R-R-x-[FLIVM] [i..i+4)
    # - 1.0 on 5-mer [ST]-R-R-x-[FLIVM] [i..i+5)
    # - Strictly 0.0 on single-arginine S-R-x-[FLIVM] / T-R-x-[FLIVM].
    tat = np.zeros(n, dtype=np.float64)
    if n >= 2:
        rr_hit = (aa[:-1] == AA_R) & (aa[1:] == AA_R)
        if np.any(rr_hit):
            for idx_rr in np.flatnonzero(rr_hit):
                i = int(idx_rr)
                tat[i : i + 2] = np.maximum(tat[i : i + 2], 0.5)
                if i + 3 < n and bool(_TAT_HYDRO_MASK[int(aa[i + 3])]):
                    start = i - 1 if (i >= 1 and bool(_TAT_PRE_MASK[int(aa[i - 1])])) else i
                    tat[start : i + 4] = 1.0

    # C-terminal outer-membrane BAM beta-signal (active strictly on pos_from_c < 15).
    cterm_beta = np.zeros(n, dtype=np.float64)
    if n >= 1:
        tail_start = max(0, n - 15)
        tail = aa[tail_start:n]
        arom_mask = _BETA_AROM_MASK[tail]
        arom_frac = float(np.mean(arom_mask))
        has_alt_pair = bool(tail.size >= 3 and np.any(arom_mask[:-2] & arom_mask[2:]))
        sig_val = 0.5 * arom_frac + (0.5 if has_alt_pair else 0.0)
        cterm_beta[tail_start:n] = sig_val

    return axa, vh_score, lipobox, tat, cterm_beta


def compute_biophys_1d_features(aa_u8: np.ndarray) -> np.ndarray:
    """Computes exact deterministic [L, 18] float32 biophysical features strictly from aa_u8 (0..=20)."""
    aa = np.asarray(aa_u8, dtype=np.intp)
    if aa.ndim != 1:
        raise ValueError(f"aa_u8 must be 1D, got shape {aa.shape}")
    n = int(aa.size)
    if n == 0:
        return np.empty((0, BIOPHYS_1D_CHANNELS), dtype=np.float32)
    if int(aa.min()) < 0 or int(aa.max()) > UNKNOWN_AA_U8:
        raise ValueError(
            f"aa_u8 values must lie in 0..={UNKNOWN_AA_U8}, got [{int(aa.min())}, {int(aa.max())}]"
        )

    out = np.empty((n, BIOPHYS_1D_CHANNELS), dtype=np.float32)

    # Family 1: Hessa (2007) L=19 biological insertion dG_app
    out[:, 0] = _compute_hessa_dg_norm(aa).astype(np.float32)

    # Family 2: Kyte-Doolittle (1982) smoothed W=9, W=19 & local step gradient
    kd = KYTE_DOOLITTLE_21[aa]
    out[:, 1] = (_centered_window_mean(kd, 4) / 4.5).astype(np.float32)
    out[:, 2] = (_centered_window_mean(kd, 9) / 4.5).astype(np.float32)
    out[:, 3] = _compute_kd_step_gradient(kd).astype(np.float32)

    # Family 3: Eisenberg (1984) 100 deg alpha (W=15) & 180 deg beta (W=9) hydrophobic moments
    mu_alpha, mu_beta = _compute_eisenberg_moments(aa)
    out[:, 4] = mu_alpha.astype(np.float32)
    out[:, 5] = mu_beta.astype(np.float32)

    # Family 4: Multi-scale von Heijne (1986/1992) positive-inside charge asymmetry
    charge = NET_CHARGE_21[aa]
    out[:, 6] = _centered_window_mean(charge, 7).astype(np.float32)
    out[:, 7] = _centered_window_mean(charge, 22).astype(np.float32)
    fwd40, bwd40, fwd120, bwd120 = _compute_bidirectional_charge_emas(charge)
    out[:, 8] = fwd40.astype(np.float32)
    out[:, 9] = bwd40.astype(np.float32)
    out[:, 10] = fwd120.astype(np.float32)
    out[:, 11] = bwd120.astype(np.float32)

    # Family 5: Sorting-signal, cleavage & C-terminal beta-signal motifs
    mtp_raw = MTP_COMP_21[aa]
    out[:, 12] = _centered_window_mean(mtp_raw, 7).astype(np.float32)
    axa, vh_score, lipobox, tat, cterm_beta = _compute_motif_channels(aa)
    out[:, 13] = axa.astype(np.float32)
    out[:, 14] = vh_score.astype(np.float32)
    out[:, 15] = lipobox.astype(np.float32)
    out[:, 16] = tat.astype(np.float32)
    out[:, 17] = cterm_beta.astype(np.float32)

    return out
