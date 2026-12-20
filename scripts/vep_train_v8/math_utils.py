# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NumPy zero-`torch` mathematical primitives and Castagnoli CRC-32C."""

from __future__ import annotations

import importlib
import importlib.util
import math
import struct

import numpy as np
import numpy.typing as npt

_NUM_AA = 20
_NUM_PHYLO_SHELLS_V4 = 5
_NUM_GNM_CH = 3
_S3D_GNM_DIM = 4


def encode_struct3d_gnm_block_numpy(
    gnm_dynamics: npt.NDArray[np.float16] | npt.NDArray[np.float32] | None,
    coord_mask: npt.NDArray[np.bool_],
    *,
    has_gnm_flag: bool = True,
) -> npt.NDArray[np.float32]:
    """Pinned `[67..71)` sequence-free GNM 4D feature block."""
    cm = np.asarray(coord_mask, dtype=np.bool_)
    seq_len = int(cm.shape[0])
    out = np.zeros((seq_len, _S3D_GNM_DIM), dtype=np.float32)
    if (not has_gnm_flag) or gnm_dynamics is None or seq_len == 0 or (not bool(np.any(cm))):
        return out
    g = np.asarray(gnm_dynamics, dtype=np.float32)
    if g.shape != (seq_len, _NUM_GNM_CH):
        raise ValueError(f"gnm_dynamics shape mismatch: expected ({seq_len}, {_NUM_GNM_CH}), got {g.shape}")
    site_has_gnm = cm & np.all(np.isfinite(g), axis=-1) & (g[:, 1] > np.float32(0.0))
    if not bool(np.any(site_has_gnm)):
        return out
    g_safe = np.where(site_has_gnm[:, None], g, np.float32(0.0))
    z, ten = np.float32(0.0), np.float32(10.0)
    out[:, 0] = np.where(site_has_gnm, np.clip(g_safe[:, 0], z, ten), z)
    out[:, 1] = np.where(site_has_gnm, np.clip(np.log1p(np.maximum(g_safe[:, 1], z)), z, ten), z)
    out[:, 2] = np.where(site_has_gnm, np.clip(g_safe[:, 2], z, ten), z)
    out[:, 3] = site_has_gnm.astype(np.float32)
    return out


def dequantize_gauss_dca_j_pair(
    j_i8: npt.NDArray[np.int8],
    scale_f16: npt.NDArray[np.float16] | npt.NDArray[np.float32] | float,
) -> npt.NDArray[np.float32]:
    """Dequantizes `#41 gauss_dca_j_pairs` int8 coupling block(s) to double-centered fp32 `[..., 20, 20]`."""
    arr = np.asarray(j_i8, dtype=np.float32)
    if arr.shape[-1] == _NUM_AA * _NUM_AA:
        arr = arr.reshape(*arr.shape[:-1], _NUM_AA, _NUM_AA)
    sc = np.nan_to_num(np.asarray(scale_f16, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) * np.float32(1.0 / 127.0)
    while sc.ndim < arr.ndim:
        sc = sc[..., None]
    j = arr * sc
    j = j - j.mean(axis=-1, keepdims=True)
    j = j - j.mean(axis=-2, keepdims=True)
    return np.asarray(j, dtype=np.float32)


def compute_cross_shell_jsd_dh_numpy(
    shell_probs: npt.NDArray[np.float32],
    shell_present: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Adjacent 5-shell base-2 JSD `[L, 4]` in `[0, 1]` and delta-H `[L, 4]` in `[-1, 1]`."""
    seq_len = int(shell_probs.shape[0])
    jsd_out = np.zeros((seq_len, _NUM_PHYLO_SHELLS_V4 - 1), dtype=np.float32)
    dh_out = np.zeros((seq_len, _NUM_PHYLO_SHELLS_V4 - 1), dtype=np.float32)
    if seq_len == 0:
        return jsd_out, dh_out
    p = np.maximum(np.asarray(shell_probs, dtype=np.float32), np.float32(0.0))
    pres = np.asarray(shell_present, dtype=np.bool_)
    p_sum = p.sum(axis=-1, keepdims=True)
    p_valid = pres & (p_sum[..., 0] > np.float32(1.0e-6))
    p_norm = np.where(p_valid[..., None], p / np.maximum(p_sum, np.float32(1.0e-6)), np.float32(0.0))
    inv_log2_20 = np.float32(1.0 / math.log2(float(_NUM_AA)))
    h_bits = -np.where(p_norm > np.float32(0.0), p_norm * np.log2(np.maximum(p_norm, np.float32(1.0e-30))), np.float32(0.0)).sum(axis=-1)
    h_norm = np.clip(h_bits * inv_log2_20, np.float32(0.0), np.float32(1.0))
    for s in range(_NUM_PHYLO_SHELLS_V4 - 1):
        both = p_valid[:, s] & p_valid[:, s + 1]
        if not bool(np.any(both)):
            continue
        p0, p1 = p_norm[:, s, :], p_norm[:, s + 1, :]
        m_safe = np.maximum(np.float32(0.5) * (p0 + p1), np.float32(1.0e-30))
        kl0 = np.where(p0 > np.float32(0.0), p0 * np.log2(np.maximum(p0, np.float32(1.0e-30)) / m_safe), np.float32(0.0)).sum(axis=-1)
        kl1 = np.where(p1 > np.float32(0.0), p1 * np.log2(np.maximum(p1, np.float32(1.0e-30)) / m_safe), np.float32(0.0)).sum(axis=-1)
        jsd_out[:, s] = np.where(both, np.clip(np.float32(0.5) * (kl0 + kl1), np.float32(0.0), np.float32(1.0)), np.float32(0.0))
        dh_out[:, s] = np.where(both, np.clip(h_norm[:, s + 1] - h_norm[:, s], np.float32(-1.0), np.float32(1.0)), np.float32(0.0))
    return jsd_out, dh_out


def _reg_lower_gamma_f64(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if a <= 0.0:
        raise ValueError(f"Gamma shape a must be > 0, got {a}")
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        ap, term, total = a, 1.0 / a, 1.0 / a
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1.0e-15:
                break
        return min(max(total * math.exp(log_pref), 0.0), 1.0)
    fpmin = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 301):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = max(abs(an * d + b), fpmin) * (1.0 if (an * d + b) >= 0.0 else -1.0)
        c_raw = b + an / c
        c = max(abs(c_raw), fpmin) * (1.0 if c_raw >= 0.0 else -1.0)
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1.0e-15:
            break
    return min(max(1.0 - math.exp(log_pref) * h, 0.0), 1.0)


def _reg_lower_gamma_inv_f64(a: float, p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError(f"Quantile p must be in (0, 1), got {p}")
    lo, hi = 0.0, max(a, 1.0)
    for _ in range(120):
        if _reg_lower_gamma_f64(a, hi) >= p:
            break
        lo, hi = hi, hi * 2.0
    x = 0.5 * (lo + hi) if (lo + hi) > 0.0 else 0.5 * hi
    lgamma_a = math.lgamma(a)
    for _ in range(80):
        f = _reg_lower_gamma_f64(a, x) - p
        if abs(f) <= 1.0e-14:
            break
        if f < 0.0:
            lo = x
        else:
            hi = x
        log_df = (a - 1.0) * math.log(max(x, 1.0e-300)) - x - lgamma_a
        df = math.exp(log_df) if log_df > -690.0 else 0.0
        x_new = x - f / df if df > 1.0e-300 else 0.5 * (lo + hi)
        if not (lo < x_new < hi):
            x_new = 0.5 * (lo + hi)
        if abs(x_new - x) <= 1.0e-14 * max(1.0, x):
            return float(x_new)
        x = x_new
    return float(x)


def compute_yang_gamma4_rates_numpy(alpha: float) -> npt.NDArray[np.float64]:
    """Yang (1994) exact unit-mean 4-category discrete Gamma rates in fp64."""
    a = float(alpha)
    if (not math.isfinite(a)) or a <= 0.0:
        raise ValueError(f"Discrete-Gamma alpha must be finite > 0, got {alpha!r}")
    b1, b2, b3 = _reg_lower_gamma_inv_f64(a, 0.25), _reg_lower_gamma_inv_f64(a, 0.50), _reg_lower_gamma_inv_f64(a, 0.75)
    c1, c2, c3 = _reg_lower_gamma_f64(a + 1.0, b1), _reg_lower_gamma_f64(a + 1.0, b2), _reg_lower_gamma_f64(a + 1.0, b3)
    rates = np.maximum(np.array([4.0 * c1, 4.0 * (c2 - c1), 4.0 * (c3 - c2), 4.0 * (1.0 - c3)], dtype=np.float64), 1.0e-12)
    rates *= 4.0 / float(rates.sum())
    return rates


def _build_crc32c_tables() -> tuple[list[int], list[list[int]]]:
    t0 = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        t0[i] = c
    tables = [t0]
    for _ in range(7):
        tables.append([t0[val & 0xFF] ^ (val >> 8) for val in tables[-1]])
    return t0, tables


_CRC32C_T0, _CRC32C_S8 = _build_crc32c_tables()
_GOOGLE_CRC32C_MOD: object | None = (
    importlib.import_module("google_crc32c") if importlib.util.find_spec("google_crc32c") is not None else None
)


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Computes exact Castagnoli CRC-32C matching Rust `crc32c::crc32c`."""
    if _GOOGLE_CRC32C_MOD is not None:
        val_fn, ext_fn = getattr(_GOOGLE_CRC32C_MOD, "value", None), getattr(_GOOGLE_CRC32C_MOD, "extend", None)
        if callable(val_fn) and callable(ext_fn):
            return int(val_fn(data) if init == 0 else ext_fn(init, data))
    view = memoryview(data)
    crc = (~init) & 0xFFFF_FFFF
    t0, t1, t2, t3, t4, t5, t6, t7 = _CRC32C_S8
    n8 = len(view) & ~7
    if n8 > 0:
        for lo, hi in struct.iter_unpack("<II", view[:n8]):
            lo ^= crc
            crc = (
                t7[lo & 0xFF] ^ t6[(lo >> 8) & 0xFF] ^ t5[(lo >> 16) & 0xFF] ^ t4[(lo >> 24) & 0xFF]
                ^ t3[hi & 0xFF] ^ t2[(hi >> 8) & 0xFF] ^ t1[(hi >> 16) & 0xFF] ^ t0[(hi >> 24) & 0xFF]
            )
    for b in view[n8:]:
        crc = t0[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFF_FFFF
