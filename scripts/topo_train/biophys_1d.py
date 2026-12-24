# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic, pure-Rust-portable O(L) 1D biophysical (23-ch) & PSSM profile (3-ch) features.

All 23 1D channels and 3 PSSM profile channels use float64 accumulators cast to float32, are
strictly finite, strictly bounded ([-1, 1] or [0, 1]), strictly length-invariant (zero padding
leakage), and aligned bit-for-bit with pvault-core lookup tables (canonical Residue ordering
0..19 = A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y; 20 = Unknown X).

Peer-reviewed references:
- Hessa, T. et al. (2007) Nature 450:1026-1030 (L=19 biological translocon insertion dG_app).
- Kyte, J. & Doolittle, R. F. (1982) J. Mol. Biol. 157(1):105-132 (hydropathy index).
- Eisenberg, D., Weiss, R. M., & Terwilliger, T. C. (1982) Nature 299:371-374;
  Eisenberg, D., Schwarz, E., Komaromy, M., & Wall, R. (1984) J. Mol. Biol. 179(1):125-142
  (normalized consensus hydrophobicity scale & alpha/beta hydrophobic moments).
- von Heijne, G. (1986) EMBO J. 5(11):3021-3027; (1986) NAR 14(11):4683-4690;
  (1992) J. Mol. Biol. 225:487-494; Nilsson, I. & von Heijne, G. (1992) FEBS Lett. 299:243-246
  (positive-inside rule, [-3, -1, +1] SPase-I cleavage, and +1 Proline blocker).
- Claros, M. G. & Vincens, P. (1996) Eur. J. Biochem. 241:779-786; Fukasawa, Y. et al. (2015)
  Mol. Cell. Proteomics 14(4):1113-1126 (mitochondrial targeting peptide composition).
- Berks, B. C. (1996) Mol. Microbiol. 22(3):393-404; Bendtsen, J. D. et al. (2005)
  BMC Bioinformatics 6:167 (TatP obligate twin-arginine [ST]-R-R-x-[FLIVM] motif).
- Struyve, M. et al. (1991) J. Mol. Biol. 218:141-148; Kutik, S. et al. (2008) Cell 132:1011-1024
  (C-terminal outer-membrane BAM beta-signal).
- Munro, S. & Pelham, H. R. B. (1987) Cell 48:899-907; Jackson, M. R. et al. (1990) EMBO J. 9:3153-3162
  (C-terminal ER retention [KH]DEL / KKXX / KXKXX).
- Neuberger, G. et al. (2003) J. Mol. Biol. 328:567-579; Swinkels, B. W. et al. (1991) EMBO J. 10:3255-3263
  (peroxisomal PTS1 [SAC][KRH][LM]$ and N-terminal PTS2).
- Kosugi, S. et al. (2009) J. Biol. Chem. 284:478-485; la Cour, T. et al. (2004) PEDS 17:527-536
  (classical mono/bipartite cNLS and CRM1 leucine-rich NES).
- Eisenhaber, B. et al. (1998) Protein Eng. 11:1155-1161; Gislason, M. H. et al. (2021)
  Bioinformatics 37:3763-3769 (NetGPI C-terminal omega-site + hydrophobic propeptide tail).
- Tsirigos, K. D. et al. (2015) NAR 43:W401-W407 (TOPCONS2 / BOCTOPUS2 profile-level biophysics).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    from scipy.signal import lfilter as _scipy_lfilter  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - pure-NumPy fallback when scipy is absent
    _scipy_lfilter = None

from .constants import (
    BIOPHYS_1D_CHANNELS,
    BIOPHYS_1D_CHANNELS_V4,
    MSA_PROFILE_CHANNELS,
    PSSM_PROFILE_CHANNELS,
    UNKNOWN_AA_U8,
)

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
    "er_retention_motif",
    "peroxisomal_pts_motif",
    "nls_nes_motif",
    "gpi_anchor_cterm",
    "spase_i_p1_pro_blocker",
)
assert len(BIOPHYS_1D_CHANNEL_NAMES) == BIOPHYS_1D_CHANNELS

PSSM_PROFILE_CHANNEL_NAMES: tuple[str, ...] = (
    "pssm_hessa_dg_norm",
    "pssm_beta_moment",
    "msa_conservation_cliff",
)
assert len(PSSM_PROFILE_CHANNEL_NAMES) == PSSM_PROFILE_CHANNELS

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

# PVTOPO05 trafficking motif boolean lookup tables (length 21).
_PTS1_M3_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_S, AA_A, AA_C):
    _PTS1_M3_MASK[_aa] = True

_PTS1_M2_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_K, AA_R, AA_H):
    _PTS1_M2_MASK[_aa] = True

_PTS1_M1_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_L, AA_M):
    _PTS1_M1_MASK[_aa] = True

_PTS2_P0_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_R, AA_K):
    _PTS2_P0_MASK[_aa] = True

_PTS2_P1_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_L, AA_V, AA_I, AA_Q):
    _PTS2_P1_MASK[_aa] = True

_PTS2_P7_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_H, AA_Q):
    _PTS2_P7_MASK[_aa] = True

_PTS2_P8_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_L, AA_A, AA_F):
    _PTS2_P8_MASK[_aa] = True

_BASIC_KR_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_K, AA_R):
    _BASIC_KR_MASK[_aa] = True

_CHARGED_KRDE_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_K, AA_R, AA_D, AA_E):
    _CHARGED_KRDE_MASK[_aa] = True

_NES_HYDRO_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_L, AA_I, AA_V, AA_F, AA_M):
    _NES_HYDRO_MASK[_aa] = True

_GPI_OMEGA_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_G, AA_A, AA_S, AA_N, AA_D, AA_C):
    _GPI_OMEGA_MASK[_aa] = True

_GPI_OMEGA_P2_MASK = np.zeros(21, dtype=np.bool_)
for _aa in (AA_G, AA_A, AA_S, AA_T, AA_V, AA_D, AA_N):
    _GPI_OMEGA_P2_MASK[_aa] = True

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
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty
    g40 = _EMA_GAMMA_40
    g120 = _EMA_GAMMA_120

    if _scipy_lfilter is not None:
        lfilter_fn: Any = _scipy_lfilter
        steps = np.arange(1, n + 1, dtype=np.float64)
        d40 = (1.0 - np.power(g40, steps)) / (1.0 - g40)
        d120 = (1.0 - np.power(g120, steps)) / (1.0 - g120)
        q_rev = charge[::-1]
        fwd40_arr = np.asarray(lfilter_fn([1.0], [1.0, -g40], charge), dtype=np.float64) / d40
        bwd40_arr = (
            np.asarray(lfilter_fn([1.0], [1.0, -g40], q_rev), dtype=np.float64) / d40
        )[::-1]
        fwd120_arr = np.asarray(lfilter_fn([1.0], [1.0, -g120], charge), dtype=np.float64) / d120
        bwd120_arr = (
            np.asarray(lfilter_fn([1.0], [1.0, -g120], q_rev), dtype=np.float64) / d120
        )[::-1]
        return fwd40_arr, bwd40_arr, fwd120_arr, bwd120_arr

    q_list = charge.tolist()
    fwd40 = [0.0] * n
    fwd120 = [0.0] * n
    n40 = 0.0
    d40_s = 0.0
    n120 = 0.0
    d120_s = 0.0
    for i in range(n):
        qi = q_list[i]
        n40 = g40 * n40 + qi
        d40_s = g40 * d40_s + 1.0
        fwd40[i] = n40 / d40_s
        n120 = g120 * n120 + qi
        d120_s = g120 * d120_s + 1.0
        fwd120[i] = n120 / d120_s

    bwd40 = [0.0] * n
    bwd120 = [0.0] * n
    n40 = 0.0
    d40_s = 0.0
    n120 = 0.0
    d120_s = 0.0
    for i in range(n - 1, -1, -1):
        qi = q_list[i]
        n40 = g40 * n40 + qi
        d40_s = g40 * d40_s + 1.0
        bwd40[i] = n40 / d40_s
        n120 = g120 * n120 + qi
        d120_s = g120 * d120_s + 1.0
        bwd120[i] = n120 / d120_s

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


def _compute_v5_trafficking_motif_channels(
    aa: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes PVTOPO05 channels 18..22 (ER retention, PTS1/PTS2, NLS/NES, GPI-anchor, SPase-I +1 Pro)."""
    n = int(aa.size)

    # Ch 18: C-term ER retention ([KH]DEL$ = 1.0, KKXX$ / KXKXX$ = 0.75)
    er_ret = np.zeros(n, dtype=np.float64)
    if n >= 4:
        a_m4 = int(aa[n - 4])
        a_m3 = int(aa[n - 3])
        if a_m4 in (AA_K, AA_H) and a_m3 == AA_D and int(aa[n - 2]) == AA_E and int(aa[n - 1]) == AA_L:
            er_ret[n - 4 : n] = 1.0
        if a_m4 == AA_K and a_m3 == AA_K:
            er_ret[n - 4 : n] = np.maximum(er_ret[n - 4 : n], 0.75)
    if n >= 5 and int(aa[n - 5]) == AA_K and int(aa[n - 3]) == AA_K:
        er_ret[n - 5 : n] = np.maximum(er_ret[n - 5 : n], 0.75)

    # Ch 19: Peroxisomal PTS1 ([SAC][KRH][LM]$ = 1.0) + N-term PTS2 ([RK][LVIQ]x{5}[HQ][LAF] = 0.75)
    pts = np.zeros(n, dtype=np.float64)
    if (
        n >= 3
        and bool(_PTS1_M3_MASK[int(aa[n - 3])])
        and bool(_PTS1_M2_MASK[int(aa[n - 2])])
        and bool(_PTS1_M1_MASK[int(aa[n - 1])])
    ):
        pts[n - 3 : n] = 1.0
    pts2_limit = min(n, 45) - 8
    if pts2_limit > 0:
        pts2_hits = (
            _PTS2_P0_MASK[aa[:pts2_limit]]
            & _PTS2_P1_MASK[aa[1 : pts2_limit + 1]]
            & _PTS2_P7_MASK[aa[7 : pts2_limit + 7]]
            & _PTS2_P8_MASK[aa[8 : pts2_limit + 8]]
        )
        for idx_hit in np.flatnonzero(pts2_hits):
            ii = int(idx_hit)
            pts[ii : ii + 9] = np.maximum(pts[ii : ii + 9], 0.75)

    # Ch 20: Signed mono/bipartite cNLS (+1.0 / +0.75) minus CRM1 leucine-rich NES (-0.75) in [-1, 1]
    nls = np.zeros(n, dtype=np.float64)
    nes = np.zeros(n, dtype=np.float64)
    basic_flags = _BASIC_KR_MASK[aa]
    if n >= 4:
        b0 = basic_flags[:-3]
        b1 = basic_flags[1:-2]
        b2 = basic_flags[2:-1]
        b3 = basic_flags[3:]
        # Monopartite cNLS: K[KR]x[KR] or [KR]{4}
        mono_hits = ((aa[:-3] == AA_K) & b1 & b3) | (b0 & b1 & b2 & b3)
        for idx_hit in np.flatnonzero(mono_hits):
            ii = int(idx_hit)
            nls[ii : ii + 4] = 1.0
        # Bipartite cNLS: [KR]{2} x{10..12} (>=3 [KR] in 5 aa)
        if n >= 17:
            pair_kr = basic_flags[:-1] & basic_flags[1:]
            if bool(np.any(pair_kr)):
                cs_kr = np.empty(n + 1, dtype=np.intp)
                cs_kr[0] = 0
                np.cumsum(basic_flags, out=cs_kr[1:])
                for spacer in (10, 11, 12):
                    span_len = 7 + spacer
                    count_i = n - span_len + 1
                    if count_i <= 0:
                        continue
                    bi_tail_s = np.arange(count_i, dtype=np.intp) + (2 + spacer)
                    bi_hits = pair_kr[:count_i] & ((cs_kr[bi_tail_s + 5] - cs_kr[bi_tail_s]) >= 3)
                    for idx_hit in np.flatnonzero(bi_hits):
                        ii = int(idx_hit)
                        nls[ii : ii + span_len] = np.maximum(nls[ii : ii + span_len], 0.75)

    if n >= 9:
        hydro_flags = _NES_HYDRO_MASK[aa]
        is_leu = (aa == AA_L).astype(np.int8)
        for d1 in (3, 4):
            for d2 in (3, 4):
                span = d1 + d2 + 2
                m = n - span
                if m <= 0:
                    continue
                h_ok = (
                    hydro_flags[:m]
                    & hydro_flags[d1 : d1 + m]
                    & hydro_flags[d1 + d2 : d1 + d2 + m]
                    & hydro_flags[span : span + m]
                )
                if bool(np.any(h_ok)):
                    hits = np.flatnonzero(h_ok)
                    leu_cnt = (
                        is_leu[hits]
                        + is_leu[hits + d1]
                        + is_leu[hits + d1 + d2]
                        + is_leu[hits + span]
                    )
                    for idx_hit in hits[leu_cnt >= 2]:
                        ii = int(idx_hit)
                        nes[ii : ii + span + 1] = np.maximum(nes[ii : ii + span + 1], 0.75)
    nls_nes = np.clip(nls - nes, -1.0, 1.0)

    # Ch 21: C-term GPI-anchor omega-site + hydrophobic C-tail (active strictly on C-term 35 aa, n >= 20)
    gpi = np.zeros(n, dtype=np.float64)
    if n >= 20:
        tail_s = n - 15
        tail_aa = aa[tail_s:n]
        n_chg = int(np.sum(_CHARGED_KRDE_MASK[tail_aa]))
        if n_chg <= 1:
            kd_tail = float(np.mean(KYTE_DOOLITTLE_21[tail_aa]))
            tail_score = min(max((kd_tail - 1.0) / 2.5, 0.0), 1.0)
            if tail_score > 0.0:
                gpi[tail_s:n] = 0.5 * tail_score
                omega_lo = max(0, n - 35)
                omega_hi = min(tail_s, n - 2)
                if omega_hi > omega_lo:
                    om_mask = _GPI_OMEGA_MASK[aa[omega_lo:omega_hi]] & _GPI_OMEGA_P2_MASK[
                        aa[omega_lo + 2 : omega_hi + 2]
                    ]
                    if bool(np.any(om_mask)):
                        gpi[omega_lo:omega_hi] = np.where(
                            om_mask, np.maximum(gpi[omega_lo:omega_hi], tail_score), gpi[omega_lo:omega_hi]
                        )

    # Ch 22: SPase-I +1 Proline blocker (seq[t+1] == 'P')
    pro_p1 = np.zeros(n, dtype=np.float64)
    if n >= 2:
        pro_p1[:-1] = (aa[1:] == AA_P).astype(np.float64)

    return er_ret, pts, nls_nes, gpi, pro_p1


def compute_biophys_1d_features(
    aa_u8: np.ndarray,
    *,
    include_v5_motifs: bool = True,
) -> npt.NDArray[np.float32]:
    """Computes exact deterministic [L, 23] (or [L, 18] when include_v5_motifs=False) float32 features."""
    aa = np.asarray(aa_u8, dtype=np.intp)
    if aa.ndim != 1:
        raise ValueError(f"aa_u8 must be 1D, got shape {aa.shape}")
    n = int(aa.size)
    n_ch = BIOPHYS_1D_CHANNELS if include_v5_motifs else BIOPHYS_1D_CHANNELS_V4
    if n == 0:
        return np.empty((0, n_ch), dtype=np.float32)
    if int(aa.min()) < 0 or int(aa.max()) > UNKNOWN_AA_U8:
        raise ValueError(
            f"aa_u8 values must lie in 0..={UNKNOWN_AA_U8}, got [{int(aa.min())}, {int(aa.max())}]"
        )

    out = np.empty((n, n_ch), dtype=np.float32)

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

    # Family 6 (PVTOPO05): Trafficking & SPase-I +1 Proline blocker motifs (ch 18..22)
    if include_v5_motifs:
        er_ret, pts, nls_nes, gpi, pro_p1 = _compute_v5_trafficking_motif_channels(aa)
        out[:, 18] = er_ret.astype(np.float32)
        out[:, 19] = pts.astype(np.float32)
        out[:, 20] = nls_nes.astype(np.float32)
        out[:, 21] = gpi.astype(np.float32)
        out[:, 22] = pro_p1.astype(np.float32)

    return out


_PSSM_GAP_MAX = 1.0 - 1.0e-4
_PSSM_MASS_MIN = 1.0e-4
_HESSA_DG_19_AA20 = HESSA_DG_19_MCAL[:, :20]  # [19, 20] float64
_EISENBERG_AA20 = EISENBERG_1984_21[:20]  # [20] float64


def compute_pssm_profile_features(
    msa_profile_f32: npt.NDArray[np.float32],
    has_msa_col: npt.NDArray[np.bool_] | npt.NDArray[np.uint8] | npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Computes 3 partial-missingness-safe, parity-balanced O(L) PSSM profile channels (INV-TOPO-V5-PROFILE-AND-MOTIF-FEATS-3).

    Column j is valid iff:
      has_msa_col[j] && isfinite(gap_frac[j]) && gap_frac[j] < 1.0 - 1e-4
      && isfinite(norm_entropy[j]) && sum(max(p_msa[j, :20], 0.0)) >= 1e-4
    with renormalized p_hat[j, :20] = max(p_msa[j, :20], 0.0) / aa_mass[j].

    Channels:
      0: PSSM-Hessa dG_app (W=19, 0.0 if center invalid or < 10 valid cols)
      1: Parity-balanced PSSM-alternating beta-moment (W=9, min(1.0, |mean(H_even) - mean(H_odd)| / 3.0),
         strictly gated on center valid && n_even >= 2 && n_odd >= 2, 0.0 otherwise)
      2: MSA conservation cliff clamp(mean(norm_entropy[t..t+8]) - mean(norm_entropy[t-8..t)), -1.0, 1.0)
         over channel 21 (0.0 if either half-window has < 4 valid cols)
    """
    msa = np.asarray(msa_profile_f32, dtype=np.float64)
    if msa.ndim != 2 or msa.shape[1] != MSA_PROFILE_CHANNELS:
        raise ValueError(
            f"msa_profile_f32 must have shape [L, {MSA_PROFILE_CHANNELS}], got {msa.shape}"
        )
    n = int(msa.shape[0])
    out = np.zeros((n, PSSM_PROFILE_CHANNELS), dtype=np.float32)
    if n == 0:
        return out

    has_raw = np.asarray(has_msa_col)
    if has_raw.shape != (n,):
        raise ValueError(f"has_msa_col shape {has_raw.shape} != ({n},)")
    has_bool = (
        has_raw.astype(np.bool_, copy=False)
        if has_raw.dtype == np.bool_
        else (has_raw.astype(np.float64, copy=False) > 0.5)
    )

    p_raw = msa[:, :20]
    p_clean = np.where(np.isfinite(p_raw) & (p_raw > 0.0), p_raw, 0.0)
    aa_mass = p_clean.sum(axis=1)
    gap_frac = msa[:, 20]
    norm_ent = msa[:, 21]

    valid = (
        has_bool
        & np.isfinite(gap_frac)
        & (gap_frac < _PSSM_GAP_MAX)
        & np.isfinite(norm_ent)
        & (aa_mass >= _PSSM_MASS_MIN)
    )
    if not bool(np.any(valid)):
        return out

    # Renormalize valid rows to exact probability simplex p_hat in float64.
    p_hat = np.zeros((n, 20), dtype=np.float64)
    p_hat[valid] = p_clean[valid] / aa_mass[valid, None]

    # Channel 0: PSSM-Hessa dG_app (W=19, center valid && n_valid >= 10).
    # Precompute expected position-k Hessa values E[k, j] = p_hat[j] . HESSA_DG_19_AA20[k] for all k in 0..19.
    valid_i = valid.astype(np.intp)
    cs_valid = np.empty(n + 1, dtype=np.intp)
    cs_valid[0] = 0
    np.cumsum(valid_i, out=cs_valid[1:])

    idx = np.arange(n, dtype=np.intp)
    lo19 = np.maximum(idx - 9, 0)
    hi19 = np.minimum(idx + 10, n)
    n_valid19 = cs_valid[hi19] - cs_valid[lo19]
    hessa_active = valid & (n_valid19 >= 10)
    if bool(np.any(hessa_active)):
        # exp_pad[j + 9, k] = expected mcal at window offset k for valid column j (0 on padding/invalid).
        exp_pad = np.zeros((n + 18, 19), dtype=np.float64)
        exp_pad[9 : n + 9] = p_hat @ _HESSA_DG_19_AA20.T
        dg_sum = np.zeros(n, dtype=np.float64)
        dg_sin = np.zeros(n, dtype=np.float64)
        dg_cos = np.zeros(n, dtype=np.float64)
        for k in range(19):
            vk = exp_pad[k : k + n, k]
            dg_sum += vk
            dg_sin += vk * HESSA_SIN_100_19[k]
            dg_cos += vk * HESSA_COS_100_19[k]
        scale = 19.0 / n_valid19[hessa_active].astype(np.float64)
        dg_mcal = (
            dg_sum[hessa_active]
            + HESSA_C0 * np.hypot(dg_sin[hessa_active], dg_cos[hessa_active])
        ) * scale + HESSA_LEN_CORR_19_MCAL
        dg_out = np.zeros(n, dtype=np.float64)
        dg_out[hessa_active] = np.tanh(-(dg_mcal * 1.0e-3) / 5.0)
        out[:, 0] = dg_out.astype(np.float32)

    # Channel 1: Parity-balanced PSSM-alternating beta-moment (W=9, center valid && n_even >= 2 && n_odd >= 2).
    h_bar = p_hat @ _EISENBERG_AA20  # [n] float64 (0.0 on invalid)
    is_even = (idx & 1) == 0
    valid_even = valid & is_even
    valid_odd = valid & (~is_even)

    cs_even_cnt = np.empty(n + 1, dtype=np.intp)
    cs_odd_cnt = np.empty(n + 1, dtype=np.intp)
    cs_even_sum = np.empty(n + 1, dtype=np.float64)
    cs_odd_sum = np.empty(n + 1, dtype=np.float64)
    cs_even_cnt[0] = 0
    cs_odd_cnt[0] = 0
    cs_even_sum[0] = 0.0
    cs_odd_sum[0] = 0.0
    np.cumsum(valid_even.astype(np.intp), out=cs_even_cnt[1:])
    np.cumsum(valid_odd.astype(np.intp), out=cs_odd_cnt[1:])
    np.cumsum(np.where(valid_even, h_bar, 0.0), out=cs_even_sum[1:])
    np.cumsum(np.where(valid_odd, h_bar, 0.0), out=cs_odd_sum[1:])

    lo9 = np.maximum(idx - 4, 0)
    hi9 = np.minimum(idx + 5, n)
    n_even = cs_even_cnt[hi9] - cs_even_cnt[lo9]
    n_odd = cs_odd_cnt[hi9] - cs_odd_cnt[lo9]
    beta_active = valid & (n_even >= 2) & (n_odd >= 2)
    if bool(np.any(beta_active)):
        beta_out = np.zeros(n, dtype=np.float64)
        mean_even = (cs_even_sum[hi9[beta_active]] - cs_even_sum[lo9[beta_active]]) / n_even[
            beta_active
        ].astype(np.float64)
        mean_odd = (cs_odd_sum[hi9[beta_active]] - cs_odd_sum[lo9[beta_active]]) / n_odd[
            beta_active
        ].astype(np.float64)
        beta_out[beta_active] = np.minimum(1.0, np.abs(mean_even - mean_odd) / 3.0)
        out[:, 1] = beta_out.astype(np.float32)

    # Channel 2: MSA conservation cliff over channel 21 (norm_entropy), gated on n_left >= 4 && n_right >= 4.
    cs_ent = np.empty(n + 1, dtype=np.float64)
    cs_ent[0] = 0.0
    np.cumsum(np.where(valid, norm_ent, 0.0), out=cs_ent[1:])

    left_lo = np.maximum(idx - 8, 0)
    left_hi = idx
    right_lo = idx
    right_hi = np.minimum(idx + 8, n)
    n_left = cs_valid[left_hi] - cs_valid[left_lo]
    n_right = cs_valid[right_hi] - cs_valid[right_lo]
    cliff_active = (n_left >= 4) & (n_right >= 4)
    if bool(np.any(cliff_active)):
        cliff_out = np.zeros(n, dtype=np.float64)
        mean_left = (cs_ent[left_hi[cliff_active]] - cs_ent[left_lo[cliff_active]]) / n_left[
            cliff_active
        ].astype(np.float64)
        mean_right = (cs_ent[right_hi[cliff_active]] - cs_ent[right_lo[cliff_active]]) / n_right[
            cliff_active
        ].astype(np.float64)
        cliff_out[cliff_active] = np.clip(mean_right - mean_left, -1.0, 1.0)
        out[:, 2] = cliff_out.astype(np.float32)

    return out
