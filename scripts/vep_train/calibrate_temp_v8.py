# SPDX-License-Identifier: AGPL-3.0-or-later
"""Option-A 48-Cell Importance-Weighted Unsupervised Potts & Indel-HMM Temperature Calibrator (`PVVEP08`).

Calibrates scalar Potts temperature `T*_s3d` (`Struct3dTowerV4`) or `T*_evo` (`EvoTowerV6`) on the
held-out Option-A validation fold (`--val-fold 1`, `16,503` records) minimizing importance-weighted
unsupervised Potts pseudo-likelihood NLL over homolog sequences — using ZERO experimental mutation
labels (`INV-W1-FOLD-OVERRIDE-1`, `INV-P2B-CALIB-MATH-AND-O1-MEM-4`).

Key Guarantees:
- Fail-closed `--fold-override` validation via `fold_override.py::load_fold_override`
  (`validate_val_fold` rejects train-only `val_fold = 0`, `validate_corpus_complete` verifies exact
  shard filenames, record counts, and `seq_hash64` SHA-256 digests).
- Bit-for-bit Option-A 48-cell `(stratum x neff_bin x seq_len_bin)` bin mapping matching Rust
  `pvault/crates/vep-train/src/folds.rs::OptionACellIndex::from_parts`.
- Exact homolog-conditioned Potts pseudo-likelihood (`x^{(k)}_{-i}`, with optional `--drop-hopfield`
  parity for `EvoTowerV6`) and `w_{c(p)} / K_p` per-homolog normalization eliminating up to `32x`
  `NeffBin` homolog-count confounding.
- Exact provably convex exponential-family `t_hmm_diagnostic` over `ok_both_m` (3-way M-state
  simplex CE), `ok_dd` (BCE), and `ok_ii` (BCE), excluding non-convex marginal endpoint terms.
- Bounded-memory solver: single-pass exact damped Newton (`< 1e-9`) for small corpora (`<= 500k`
  sites), transitioning seamlessly to causal `O(1)`-RAM multi-pass cubic-Hermite + exact Newton
  verification (`< 1e-6`, `< 100 MiB` RAM) on full `16,503`-protein `val_fold = 1`.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from .constants import (
    AuxPresenceFlags,
    MsaDepthTier,
    NUM_AA_CHANNELS,
    PVVEP07_MAX_POTTS_TEMP,
    VepCorpusStratum,
)
from .dataset import PvvshdCorpus
from .features import ModalityDropoutConfig
from .fold_override import FoldOverrideMap, load_fold_override
from .model import potts_conditional_logits
from .model_v2 import (
    EVO_V6_MODEL_ARCH,
    STRUCT3D_V4_MODEL_ARCH,
    _packed_lowrank_and_gdca_cond_logits,
    build_struct3d_v2_sample_numpy,
    collate_struct3d_v2_batch,
    load_v2_tower_checkpoint_for_eval,
    quarantine_struct3d_query_edges,
)
from .pvvep08 import (
    EvoTowerV6,
    EvoTowerV6Config,
    Struct3dTowerV4,
    Struct3dTowerV4Config,
    build_evo_v6_sample_numpy,
    collate_evo_v6_batch,
)
from .train import _atomic_write_bytes

CALIB_SCHEMA_VERSION: str = "PVVEP08_TEMP_CALIB_V1"
OPTION_A_NUM_CELLS: int = 48
DEFAULT_MIN_TEMP: float = 0.1
DEFAULT_MAX_TEMP: float = float(PVVEP07_MAX_POTTS_TEMP)  # 10.0
DEFAULT_GRID_POINTS: int = 49
DEFAULT_IN_RAM_MAX_SITES: int = 500_000
DEFAULT_ECE_BINS: int = 15
_PROB_CLAMP_EPS: float = 1.0e-7


class CalibTargetMode(str, Enum):
    """Closed target-sequence mode for unsupervised Potts temperature calibration."""

    HOMOLOG = "homolog"
    WT = "wt"


# ---------------------------------------------------------------------------
# Option-A 48-Cell Mapping (Bit-Exact Parity with Rust `folds.rs`)
# ---------------------------------------------------------------------------


def option_a_stratum_index(stratum_u8: int) -> int:
    """Maps `PVVSHD` `VepCorpusStratum` u8 (`1=pdb100, 2=afdb_swissprot, 3=msa_only`) -> `0..2`."""
    s = int(stratum_u8)
    if s == int(VepCorpusStratum.PDB100):
        return 0
    if s == int(VepCorpusStratum.AFDB_SWISSPROT):
        return 1
    if s == int(VepCorpusStratum.MSA_ONLY):
        return 2
    raise ValueError(f"Unknown VepCorpusStratum u8={stratum_u8!r} (expected 1=pdb100, 2=afdb_swissprot, 3=msa_only)")


def option_a_neff_bin_index(n_eff_full: float) -> int:
    """Exact mirror of Rust `folds.rs::NeffBin::from_neff` -> `0..3`."""
    val = float(n_eff_full)
    if (not math.isfinite(val)) or val < 10.0:
        return 0
    if val < 64.0:
        return 1
    if val < 256.0:
        return 2
    return 3


def option_a_seq_len_bin_index(seq_len: int) -> int:
    """Exact mirror of Rust `folds.rs::SeqLenBin::from_seq_len` -> `0..3`."""
    n = int(seq_len)
    if n < 150:
        return 0
    if n < 300:
        return 1
    if n < 600:
        return 2
    return 3


def option_a_cell_index(stratum_u8: int, n_eff_full: float, seq_len: int) -> int:
    """Exact mirror of Rust `folds.rs::OptionACellIndex::from_parts` -> `0..47`."""
    return (
        option_a_stratum_index(stratum_u8) * 16
        + option_a_neff_bin_index(n_eff_full) * 4
        + option_a_seq_len_bin_index(seq_len)
    )


def option_a_cell_labels(cell_idx: int) -> tuple[str, str, str]:
    """Decodes `0..47` -> `(stratum_label, neff_bin_label, seq_len_bin_label)` matching Rust `folds.rs`."""
    if not (0 <= int(cell_idx) < OPTION_A_NUM_CELLS):
        raise ValueError(f"cell_idx must be in 0..47, got {cell_idx}")
    s_lbls = ("pdb100", "afdb_swissprot", "msa_only")
    n_lbls = ("<10", "10..64", "64..256", ">=256")
    l_lbls = ("<150", "150..300", "300..600", ">=600")
    s_idx = int(cell_idx) // 16
    rem = int(cell_idx) % 16
    return (s_lbls[s_idx], n_lbls[rem // 4], l_lbls[rem % 4])


def load_option_a_cell_weights(fold_override_path: str | Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Loads & validates 48-cell `option_a_summary.cells[0..48].importance_weight` from `fold_override_v3.json`."""
    p = Path(fold_override_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    oas = raw.get("option_a_summary")
    if not isinstance(oas, dict) or not isinstance(oas.get("cells"), list):
        raise ValueError(f"fold-override {p} missing 'option_a_summary.cells' required for 48-cell calibration")
    cells = oas["cells"]
    if len(cells) != OPTION_A_NUM_CELLS:
        raise ValueError(f"Expected {OPTION_A_NUM_CELLS} Option-A cells in {p}, got {len(cells)}")
    weights = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.float64)
    for expected_idx, cell in enumerate(cells):
        c_idx = int(cell.get("cell_index", -1))
        if c_idx != expected_idx:
            raise ValueError(f"Option-A cells[{expected_idx}] has cell_index={c_idx} (expected {expected_idx})")
        exp_s, exp_n, exp_l = option_a_cell_labels(c_idx)
        if (cell.get("stratum"), cell.get("neff_bin"), cell.get("seq_len_bin")) != (exp_s, exp_n, exp_l):
            raise ValueError(
                f"Option-A cell[{c_idx}] label mismatch: got "
                f"{(cell.get('stratum'), cell.get('neff_bin'), cell.get('seq_len_bin'))}, "
                f"expected {(exp_s, exp_n, exp_l)}"
            )
        w = float(cell.get("importance_weight", float("nan")))
        if (not math.isfinite(w)) or w < 0.0:
            raise ValueError(f"Option-A cell[{c_idx}] has invalid importance_weight={w!r}")
        weights[c_idx] = w
    return weights, list(cells)


# ---------------------------------------------------------------------------
# Provably Convex Potts & Exponential-Family Indel-HMM Evaluators
# ---------------------------------------------------------------------------


def _potts_nll_grad_hess_batch_np(
    logits: np.ndarray,  # [N, 20] float32/64
    targets: np.ndarray,  # [N] int64 in 0..19
    weights: np.ndarray,  # [N] float64
    beta: float,
) -> tuple[float, float, float, float]:
    """Exact `(nll_sum, g_sum, h_sum, w_sum)` for Potts pseudo-likelihood at inverse temp `beta = 1/T`."""
    if logits.shape[0] == 0:
        return (0.0, 0.0, 0.0, 0.0)
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    bz = z * float(beta)
    z_max = np.max(bz, axis=-1, keepdims=True)
    shifted = bz - z_max
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    lse = z_max[:, 0] + np.log(sum_exp[:, 0])
    probs = exp_s / sum_exp

    z_y = z[np.arange(z.shape[0]), y]
    nll_i = lse - float(beta) * z_y
    ez_i = np.sum(probs * z, axis=-1)
    ez2_i = np.sum(probs * (z * z), axis=-1)
    var_i = np.maximum(ez2_i - ez_i * ez_i, 0.0)
    g_i = ez_i - z_y

    return (
        float(np.dot(w, nll_i)),
        float(np.dot(w, g_i)),
        float(np.dot(w, var_i)),
        w_sum,
    )


def _potts_nll_grad_hess_dual_weights_batch_np(
    logits: np.ndarray,
    targets: np.ndarray,
    w_imp: np.ndarray,
    w_unw: np.ndarray,
    beta: float,
) -> tuple[float, float, float, float, float, float]:
    """Fused single-softmax Potts `(nll, grad, hess)` for both `w_imp` and `w_unw` at inverse-temp `beta`."""
    if logits.shape[0] == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    wi = np.asarray(w_imp, dtype=np.float64)
    wu = np.asarray(w_unw, dtype=np.float64)

    bz = z * float(beta)
    z_max = np.max(bz, axis=-1, keepdims=True)
    shifted = bz - z_max
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    lse = z_max[:, 0] + np.log(sum_exp[:, 0])
    probs = exp_s / sum_exp

    z_y = z[np.arange(z.shape[0]), y]
    nll_i = lse - float(beta) * z_y
    ez_i = np.sum(probs * z, axis=-1)
    ez2_i = np.sum(probs * (z * z), axis=-1)
    var_i = np.maximum(ez2_i - ez_i * ez_i, 0.0)
    g_i = ez_i - z_y

    return (
        float(np.dot(wi, nll_i)),
        float(np.dot(wi, g_i)),
        float(np.dot(wi, var_i)),
        float(np.dot(wu, nll_i)),
        float(np.dot(wu, g_i)),
        float(np.dot(wu, var_i)),
    )


def _ece_accum_potts_batch_np(
    logits: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    beta: float,
    bin_w: np.ndarray,
    bin_conf: np.ndarray,
    bin_acc: np.ndarray,
) -> None:
    """Accumulates weighted 15-bin ECE statistics in-place for Potts logits scaled by `beta = 1/T`."""
    if logits.shape[0] == 0:
        return
    z = np.asarray(logits, dtype=np.float64) * float(beta)
    y = np.asarray(targets, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    exp_s = np.exp(z - z_max)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    pred = np.argmax(probs, axis=-1)
    conf = np.max(probs, axis=-1)
    correct = (pred == y).astype(np.float64)
    n_bins = int(bin_w.shape[0])
    b_idx = np.clip((conf * float(n_bins)).astype(np.int64), 0, n_bins - 1)
    np.add.at(bin_w, b_idx, w)
    np.add.at(bin_conf, b_idx, w * conf)
    np.add.at(bin_acc, b_idx, w * correct)


def _finalize_ece(bin_w: np.ndarray, bin_conf: np.ndarray, bin_acc: np.ndarray) -> float:
    total_w = float(np.sum(bin_w))
    if total_w <= 0.0:
        return 0.0
    nz = bin_w > 0.0
    return float(np.sum(np.abs(bin_acc[nz] - bin_conf[nz])) / total_w)


def _hmm_convex_nll_grad_hess_batch_np(
    hmm_logits: np.ndarray,  # [N, 4] (z_MD, z_DD, z_MI, z_II)
    hmm_targets: np.ndarray,  # [N, 4] (q_MD, q_DD, q_MI, q_II)
    hmm_valid: np.ndarray,  # [N] bitmask matching PVVSHD / indel_math.py (1=MD, 2=DD, 4=MI, 8=II)
    weights: np.ndarray,  # [N] float64
    beta: float,
) -> tuple[float, float, float, float, int]:
    """Provably convex exponential-family Indel-HMM NLL/grad/Hess strictly over `ok_both_m`, `ok_dd`, `ok_ii`.

    Canonical `PVVSHD` bitmask (`indel_math.py:200-203`):
      - bit 1 (`0x1`): `q_MD` (col 0)
      - bit 2 (`0x2`): `q_DD` (col 1)
      - bit 4 (`0x4`): `q_MI` (col 2)
      - bit 8 (`0x8`): `q_II` (col 3)

    Explicitly excludes non-convex marginal endpoint terms (`ok_only_md`, `ok_only_mi`) and non-finite
    entries so `H(beta) >= 0` unconditionally for every input (`INV-P2B-CALIB-MATH-AND-O1-MEM-4`).
    """
    if hmm_logits.shape[0] == 0:
        return (0.0, 0.0, 0.0, 0.0, 0)
    z = np.asarray(hmm_logits, dtype=np.float64)
    q_raw = np.asarray(hmm_targets, dtype=np.float64)
    v = np.asarray(hmm_valid, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)

    fin_z = np.all(np.isfinite(z), axis=-1) & np.isfinite(w) & (w > 0.0)
    fin_md = np.isfinite(q_raw[:, 0])
    fin_dd = np.isfinite(q_raw[:, 1])
    fin_mi = np.isfinite(q_raw[:, 2])
    fin_ii = np.isfinite(q_raw[:, 3])
    q = np.clip(np.where(np.isfinite(q_raw), q_raw, 0.0), 0.0, 1.0)

    nll_tot = g_tot = h_tot = w_tot = 0.0
    n_obs = 0

    # 1. Exact 3-way M-state simplex CE on ok_both_m = (bit_md [1] & bit_mi [4])
    ok_both_m = ((v & 1) != 0) & ((v & 4) != 0) & fin_z & fin_md & fin_mi
    if np.any(ok_both_m):
        zm = z[ok_both_m]
        qm = q[ok_both_m]
        wm = w[ok_both_m]
        z_md = zm[:, 0]
        z_mi = zm[:, 2]
        q_md = np.clip(qm[:, 0], 0.0, 1.0)
        q_mi = np.clip(qm[:, 2], 0.0, 1.0)
        q_sum = q_md + q_mi
        over = q_sum > 1.0
        if np.any(over):
            q_md = np.where(over, q_md / np.maximum(q_sum, _PROB_CLAMP_EPS), q_md)
            q_mi = np.where(over, q_mi / np.maximum(q_sum, _PROB_CLAMP_EPS), q_mi)
        # Logits = [0, beta * z_MD, beta * z_MI]
        b0 = np.zeros_like(z_md)
        b1 = float(beta) * z_md
        b2 = float(beta) * z_mi
        m_max = np.maximum(np.maximum(b0, b1), b2)
        e0 = np.exp(b0 - m_max)
        e1 = np.exp(b1 - m_max)
        e2 = np.exp(b2 - m_max)
        s_e = e0 + e1 + e2
        lse = m_max + np.log(s_e)
        p1 = e1 / s_e
        p2 = e2 / s_e
        ez = p1 * z_md + p2 * z_mi
        ez2 = p1 * (z_md * z_md) + p2 * (z_mi * z_mi)
        var = np.maximum(ez2 - ez * ez, 0.0)
        q_dot_z = q_md * z_md + q_mi * z_mi
        nll_tot += float(np.dot(wm, lse - float(beta) * q_dot_z))
        g_tot += float(np.dot(wm, ez - q_dot_z))
        h_tot += float(np.dot(wm, var))
        w_tot += float(np.sum(wm))
        n_obs += int(np.sum(ok_both_m))

    # 2 & 3. Binary cross-entropy on ok_dd (bit 2, col 1) and ok_ii (bit 8, col 3)
    for bit_val, col_idx, fin_col in ((2, 1, fin_dd), (8, 3, fin_ii)):
        ok = ((v & bit_val) != 0) & fin_z & fin_col
        if np.any(ok):
            zb = z[ok, col_idx]
            qb = q[ok, col_idx]
            wb = w[ok]
            bz = float(beta) * zb
            # Numerically stable softplus(bz) and sigmoid(bz)
            sp = np.where(bz > 0.0, bz + np.log1p(np.exp(-bz)), np.log1p(np.exp(bz)))
            sig = np.where(bz >= 0.0, 1.0 / (1.0 + np.exp(-bz)), np.exp(bz) / (1.0 + np.exp(bz)))
            nll_tot += float(np.dot(wb, sp - qb * bz))
            g_tot += float(np.dot(wb, (sig - qb) * zb))
            h_tot += float(np.dot(wb, sig * (1.0 - sig) * (zb * zb)))
            w_tot += float(np.sum(wb))
            n_obs += int(np.sum(ok))

    return (nll_tot, g_tot, h_tot, w_tot, n_obs)


# ---------------------------------------------------------------------------
# Convex 1D Root-Finding & Causal Bounded-Memory Streaming Solver
# ---------------------------------------------------------------------------


def make_beta_grid(
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
    num_points: int = DEFAULT_GRID_POINTS,
) -> np.ndarray:
    """Returns monotonically increasing log-spaced inverse-temperature grid `beta = 1/T`."""
    beta_lo = 1.0 / float(max_temp)
    beta_hi = 1.0 / float(min_temp)
    return np.geomspace(beta_lo, beta_hi, num=max(int(num_points), 5), dtype=np.float64)


def solve_beta_from_grid_hermite(
    beta_grid: np.ndarray,
    g_arr: np.ndarray,
    h_arr: np.ndarray,
) -> tuple[float, bool]:
    """Solves `g(beta) = 0` on a strictly convex 1D grid via monotone cubic Hermite bisection.

    Returns `(beta_hat, converged_at_boundary)`.
    """
    b = np.asarray(beta_grid, dtype=np.float64)
    g = np.asarray(g_arr, dtype=np.float64)
    h = np.maximum(np.asarray(h_arr, dtype=np.float64), 0.0)
    if g[0] >= 0.0:
        return (float(b[0]), True)
    if g[-1] <= 0.0:
        return (float(b[-1]), True)

    # Locate unique zero-crossing bracket [b_l, b_r] with g[l] <= 0 <= g[r]
    hi_idx = int(np.searchsorted(g, 0.0, side="left"))
    hi_idx = min(max(hi_idx, 1), len(b) - 1)
    lo_idx = hi_idx - 1
    bl, br = float(b[lo_idx]), float(b[hi_idx])
    gl, gr = float(g[lo_idx]), float(g[hi_idx])
    hl, hr = float(h[lo_idx]), float(h[hi_idx])
    if gl == 0.0:
        return (bl, False)
    if gr == 0.0:
        return (br, False)

    # Cubic Hermite interpolant of g(beta) on [bl, br] with derivatives hl, hr
    dx = br - bl

    def _hermite_g(x: float) -> float:
        t = (x - bl) / dx
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        return h00 * gl + h10 * dx * hl + h01 * gr + h11 * dx * hr

    a, c = bl, br
    fa = gl
    for _ in range(60):
        mid = 0.5 * (a + c)
        fm = _hermite_g(mid)
        if abs(fm) < 1.0e-14 or (c - a) <= 1.0e-12 * max(1.0, mid):
            return (mid, False)
        if (fa <= 0.0 and fm <= 0.0) or (fa >= 0.0 and fm >= 0.0):
            a, fa = mid, fm
        else:
            c = mid
    return (0.5 * (a + c), False)


def solve_convex_beta_newton(
    eval_fn: Callable[[float], tuple[float, float, float]],
    *,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
    init_beta: float = 1.0,
    tol: float = 1.0e-9,
    max_iter: int = 50,
) -> tuple[float, bool, float]:
    """Exact safeguarded damped Newton-Raphson on `beta in [1/max_temp, 1/min_temp]`.

    `eval_fn(beta)` returns `(nll, g, H)` normalized by weight sum.
    Returns `(beta_star, converged_at_boundary, last_step)`.
    """
    b_lo = 1.0 / float(max_temp)
    b_hi = 1.0 / float(min_temp)

    # Check boundary optima first (convexity guarantees global optimality)
    _, g_lo, _ = eval_fn(b_lo)
    if g_lo >= 0.0:
        return (b_lo, True, 0.0)
    _, g_hi, _ = eval_fn(b_hi)
    if g_hi <= 0.0:
        return (b_hi, True, 0.0)

    lo, hi = b_lo, b_hi
    beta = min(max(float(init_beta), b_lo), b_hi)
    last_step = float("inf")
    for _ in range(max_iter):
        _, g, h = eval_fn(beta)
        if g < 0.0:
            lo = max(lo, beta)
        elif g > 0.0:
            hi = min(hi, beta)
        else:
            return (beta, False, 0.0)
        if h > 1.0e-15:
            cand = beta - g / h
            step = abs(cand - beta)
        else:
            cand = 0.5 * (lo + hi)
            step = abs(cand - beta)
        # Safeguard inside strict bracket (lo, hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
            step = abs(cand - beta)
        last_step = step
        beta = cand
        if step < tol or (hi - lo) < tol:
            break
    return (beta, False, last_step)


@dataclass
class _PottsGridStream:
    """O(1)-RAM Pass-1 accumulator across a 49-point inverse-temp grid + T=1.0 15-bin ECE."""

    beta_grid: np.ndarray
    w_nll: np.ndarray
    w_g: np.ndarray
    w_h: np.ndarray
    w_mass: float
    u_nll: np.ndarray
    u_g: np.ndarray
    u_h: np.ndarray
    u_mass: float
    w_ece_bw: np.ndarray
    w_ece_bc: np.ndarray
    w_ece_ba: np.ndarray
    u_ece_bw: np.ndarray
    u_ece_bc: np.ndarray
    u_ece_ba: np.ndarray
    w_nll_t1_sum: float = 0.0
    u_nll_t1_sum: float = 0.0

    @classmethod
    def create(cls, beta_grid: np.ndarray, n_ece_bins: int = DEFAULT_ECE_BINS) -> "_PottsGridStream":
        m = len(beta_grid)
        return cls(
            beta_grid=beta_grid,
            w_nll=np.zeros((m,), dtype=np.float64),
            w_g=np.zeros((m,), dtype=np.float64),
            w_h=np.zeros((m,), dtype=np.float64),
            w_mass=0.0,
            u_nll=np.zeros((m,), dtype=np.float64),
            u_g=np.zeros((m,), dtype=np.float64),
            u_h=np.zeros((m,), dtype=np.float64),
            u_mass=0.0,
            w_ece_bw=np.zeros((n_ece_bins,), dtype=np.float64),
            w_ece_bc=np.zeros((n_ece_bins,), dtype=np.float64),
            w_ece_ba=np.zeros((n_ece_bins,), dtype=np.float64),
            u_ece_bw=np.zeros((n_ece_bins,), dtype=np.float64),
            u_ece_bc=np.zeros((n_ece_bins,), dtype=np.float64),
            u_ece_ba=np.zeros((n_ece_bins,), dtype=np.float64),
            w_nll_t1_sum=0.0,
            u_nll_t1_sum=0.0,
        )

    def update(self, logits: np.ndarray, targets: np.ndarray, w_imp: np.ndarray, w_unw: np.ndarray) -> None:
        if logits.shape[0] == 0:
            return
        self.w_mass += float(np.sum(w_imp))
        self.u_mass += float(np.sum(w_unw))
        for k, bk in enumerate(self.beta_grid):
            wn, wg, wh, un, ug, uh = _potts_nll_grad_hess_dual_weights_batch_np(
                logits, targets, w_imp, w_unw, float(bk)
            )
            self.w_nll[k] += wn
            self.w_g[k] += wg
            self.w_h[k] += wh
            self.u_nll[k] += un
            self.u_g[k] += ug
            self.u_h[k] += uh
        # Exact T=1.0 (beta=1.0) NLL + 15-bin ECE in a single float64 softmax pass
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(targets, dtype=np.int64)
        wi = np.asarray(w_imp, dtype=np.float64)
        wu = np.asarray(w_unw, dtype=np.float64)
        z_max = np.max(z, axis=-1, keepdims=True)
        exp_s = np.exp(z - z_max)
        sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
        lse = z_max[:, 0] + np.log(sum_exp[:, 0])
        probs = exp_s / sum_exp
        nll_t1_i = lse - z[np.arange(z.shape[0]), y]
        self.w_nll_t1_sum += float(np.dot(wi, nll_t1_i))
        self.u_nll_t1_sum += float(np.dot(wu, nll_t1_i))
        pred = np.argmax(probs, axis=-1)
        conf = np.max(probs, axis=-1)
        correct = (pred == y).astype(np.float64)
        n_bins = int(self.w_ece_bw.shape[0])
        b_idx = np.clip((conf * float(n_bins)).astype(np.int64), 0, n_bins - 1)
        np.add.at(self.w_ece_bw, b_idx, wi)
        np.add.at(self.w_ece_bc, b_idx, wi * conf)
        np.add.at(self.w_ece_ba, b_idx, wi * correct)
        np.add.at(self.u_ece_bw, b_idx, wu)
        np.add.at(self.u_ece_bc, b_idx, wu * conf)
        np.add.at(self.u_ece_ba, b_idx, wu * correct)


@dataclass
class _HmmGridStream:
    """O(1)-RAM Pass-1 accumulator for provably convex Indel-HMM temperature diagnostic."""

    beta_grid: np.ndarray
    w_nll: np.ndarray
    w_g: np.ndarray
    w_h: np.ndarray
    w_mass: float
    num_obs: int

    @classmethod
    def create(cls, beta_grid: np.ndarray) -> "_HmmGridStream":
        m = len(beta_grid)
        return cls(
            beta_grid=beta_grid,
            w_nll=np.zeros((m,), dtype=np.float64),
            w_g=np.zeros((m,), dtype=np.float64),
            w_h=np.zeros((m,), dtype=np.float64),
            w_mass=0.0,
            num_obs=0,
        )

    def update(
        self,
        hmm_logits: np.ndarray,
        hmm_targets: np.ndarray,
        hmm_valid: np.ndarray,
        w_imp: np.ndarray,
    ) -> None:
        if hmm_logits.shape[0] == 0:
            return
        obs_added = 0
        mass_added = 0.0
        for k, bk in enumerate(self.beta_grid):
            wn, wg, wh, wm, n_o = _hmm_convex_nll_grad_hess_batch_np(
                hmm_logits, hmm_targets, hmm_valid, w_imp, float(bk)
            )
            self.w_nll[k] += wn
            self.w_g[k] += wg
            self.w_h[k] += wh
            if k == 0:
                mass_added = wm
                obs_added = n_o
        self.w_mass += mass_added
        self.num_obs += obs_added


def solve_potts_temp_from_chunks(
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
) -> dict[str, Any]:
    """Exact in-RAM damped Newton solver over `(logits, targets, w_imp, w_unw)` chunks."""
    if not chunks:
        raise ValueError("Cannot solve Potts temperature from 0 valid sites")
    logits = np.concatenate([c[0] for c in chunks], axis=0)
    targets = np.concatenate([c[1] for c in chunks], axis=0)
    w_imp = np.concatenate([c[2] for c in chunks], axis=0)
    w_unw = np.concatenate([c[3] for c in chunks], axis=0)
    if float(np.sum(w_imp)) <= 0.0 or float(np.sum(w_unw)) <= 0.0:
        raise ValueError("Total calibration weight mass is <= 0")

    def _eval_w(b: float) -> tuple[float, float, float]:
        n, g, h, wm = _potts_nll_grad_hess_batch_np(logits, targets, w_imp, b)
        return (n / wm, g / wm, h / wm)

    def _eval_u(b: float) -> tuple[float, float, float]:
        n, g, h, um = _potts_nll_grad_hess_batch_np(logits, targets, w_unw, b)
        return (n / um, g / um, h / um)

    bw, bw_bnd, bw_step = solve_convex_beta_newton(_eval_w, min_temp=min_temp, max_temp=max_temp)
    bu, bu_bnd, bu_step = solve_convex_beta_newton(_eval_u, min_temp=min_temp, max_temp=max_temp)

    wn_t1, _, _ = _eval_w(1.0)
    wn_ts, _, _ = _eval_w(bw)
    un_t1, _, _ = _eval_u(1.0)
    un_ts, _, _ = _eval_u(bu)

    def _calc_ece(w_arr: np.ndarray, beta: float) -> float:
        bw_a = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
        bc_a = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
        ba_a = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
        _ece_accum_potts_batch_np(logits, targets, w_arr, beta, bw_a, bc_a, ba_a)
        return _finalize_ece(bw_a, bc_a, ba_a)

    return {
        "solver_mode": "in_ram_newton",
        "num_sites": int(logits.shape[0]),
        "weighted_t_star": float(1.0 / bw),
        "unweighted_t_star": float(1.0 / bu),
        "converged_at_boundary": bool(bw_bnd or bu_bnd),
        "weighted_converged_at_boundary": bool(bw_bnd),
        "unweighted_converged_at_boundary": bool(bu_bnd),
        "max_newton_step": float(max(bw_step, bu_step)),
        "weighted_nll_t1": float(wn_t1),
        "weighted_nll_tstar": float(wn_ts),
        "unweighted_nll_t1": float(un_t1),
        "unweighted_nll_tstar": float(un_ts),
        "weighted_ece_t1": float(_calc_ece(w_imp, 1.0)),
        "weighted_ece_tstar": float(_calc_ece(w_imp, bw)),
        "unweighted_ece_t1": float(_calc_ece(w_unw, 1.0)),
        "unweighted_ece_tstar": float(_calc_ece(w_unw, bu)),
    }


def solve_hmm_temp_from_chunks(
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
) -> tuple[float | None, int]:
    """Exact in-RAM damped Newton solver for provably convex Indel-HMM `t_hmm_diagnostic`."""
    if not chunks:
        return (None, 0)
    z = np.concatenate([c[0] for c in chunks], axis=0)
    q = np.concatenate([c[1] for c in chunks], axis=0)
    v = np.concatenate([c[2] for c in chunks], axis=0)
    w = np.concatenate([c[3] for c in chunks], axis=0)
    _, _, _, wm, n_obs = _hmm_convex_nll_grad_hess_batch_np(z, q, v, w, 1.0)
    if n_obs == 0 or wm <= 0.0:
        return (None, 0)

    def _eval_h(b: float) -> tuple[float, float, float]:
        n, g, h, mass, _ = _hmm_convex_nll_grad_hess_batch_np(z, q, v, w, b)
        return (n / mass, g / mass, h / mass)

    bh, _, _ = solve_convex_beta_newton(_eval_h, min_temp=min_temp, max_temp=max_temp)
    return (float(1.0 / bh), int(n_obs))


# ---------------------------------------------------------------------------
# Streaming Batch Iterator Over Validated Option-A `val_fold`
# ---------------------------------------------------------------------------


@dataclass
class _ExtractedBatchPayload:
    """Compact numpy arrays extracted from one validation batch."""

    potts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None  # (logits[N,20], y[N], w_imp[N], w_unw[N])
    wt_diag: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    hmm: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None  # (logits[N,4], targets[N,4], valid[N], w_imp[N])
    num_proteins_used: int
    num_proteins_skipped: int
    cell_protein_counts: np.ndarray  # [48] int64
    cell_weight_mass: np.ndarray  # [48] float64


def _collect_val_record_indices(
    shards_dir: Path,
    fold_override: FoldOverrideMap,
    val_fold: int,
    max_val_samples: int | None,
) -> tuple[list[str], list[tuple[int, int]]]:
    """Validates corpus completely via `FoldOverrideMap` and returns `(shard_files, [(shard_idx, rec_idx), ...])`."""
    manifest_p = shards_dir / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing shard manifest.json: {manifest_p}")
    manifest_bytes = manifest_p.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    shard_files = [str(s["filename"]) for s in manifest.get("shards", [])]
    if not shard_files:
        raise ValueError(f"No shards listed in {manifest_p}")

    fold_override.validate_val_fold(val_fold)
    overridden_by_file = fold_override.validate_corpus_complete(
        shards_dir,
        shard_files,
        manifest_bytes=manifest_bytes,
    )

    val_indices: list[tuple[int, int]] = []
    for s_idx, fname in enumerate(shard_files):
        fids = overridden_by_file[fname]
        for r_idx, fid in enumerate(fids):
            if int(fid) == int(val_fold):
                val_indices.append((s_idx, r_idx))
                if max_val_samples is not None and len(val_indices) >= int(max_val_samples):
                    return shard_files, val_indices
    return shard_files, val_indices


@torch.no_grad()
def _iter_calibrated_batches(
    *,
    model: Struct3dTowerV4 | EvoTowerV6,
    model_arch: str,
    device: torch.device,
    shards_dir: Path,
    val_indices: list[tuple[int, int]],
    cell_weights: np.ndarray,
    target_mode: CalibTargetMode,
    drop_hopfield: bool,
    amp_enabled: bool,
    max_tokens: int,
    max_batch_size: int,
    homolog_k_sub: int,
    compute_wt_diag: bool,
) -> Iterator[_ExtractedBatchPayload]:
    """Streams validated `val_fold` proteins in token-budgeted batches, yielding exact Potts & HMM tensors."""
    drop_cfg = ModalityDropoutConfig()
    is_s3d = model_arch == STRUCT3D_V4_MODEL_ARCH
    model.eval()

    with PvvshdCorpus(shards_dir) as corpus:
        # Map (shard_idx, rec_idx) to global corpus offset
        shard_offsets: list[int] = []
        acc_off = 0
        for sh in corpus.shards:
            shard_offsets.append(acc_off)
            acc_off += len(sh)

        batch_samples: list[Any] = []
        batch_cells: list[int] = []
        batch_w_imp: list[float] = []
        skipped_accum = 0
        cur_max_tok = 0

        def _flush_batch() -> _ExtractedBatchPayload:
            nonlocal skipped_accum
            c_counts = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.int64)
            c_mass = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.float64)
            if not batch_samples:
                sk = skipped_accum
                skipped_accum = 0
                return _ExtractedBatchPayload(None, None, None, 0, sk, c_counts, c_mass)

            n_used = 0
            n_skip = skipped_accum
            skipped_accum = 0

            potts_l: list[np.ndarray] = []
            potts_y: list[np.ndarray] = []
            potts_wi: list[np.ndarray] = []
            potts_wu: list[np.ndarray] = []
            wt_l: list[np.ndarray] = []
            wt_y: list[np.ndarray] = []
            wt_wi: list[np.ndarray] = []
            wt_wu: list[np.ndarray] = []
            hmm_l: list[np.ndarray] = []
            hmm_q: list[np.ndarray] = []
            hmm_v: list[np.ndarray] = []
            hmm_wi: list[np.ndarray] = []

            if is_s3d:
                assert isinstance(model, Struct3dTowerV4)
                batch_cpu = collate_struct3d_v2_batch(batch_samples)
                batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch_cpu.items()
                }
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model(batch, return_aux=False)
                k_q = int(out.J_ij.shape[2])
                nbr_q, q_em, _ = quarantine_struct3d_query_edges(
                    nbr_idx=batch["nbr_idx"],
                    edge_mask=batch["edge_mask"].to(torch.bool),
                    rev_edge_slot=batch["rev_edge_slot"],
                    same_chain=batch["same_chain"],
                    query_lengths=batch["query_lengths"],
                    k_query=k_q,
                )
                l_q_max = int(nbr_q.shape[1])
                h_f = out.h_i.to(torch.float32)
                j_f = out.J_ij.to(torch.float32)
                hmm_f = out.indel_hmm_logits.to(torch.float32).cpu().numpy()

                if target_mode is CalibTargetMode.WT or compute_wt_diag:
                    aa_q = batch["aa_u8"][:, :l_q_max].to(torch.long)
                    cond_wt = potts_conditional_logits(h_f, j_f, nbr_q, q_em, aa_q).cpu().numpy()
                else:
                    cond_wt = None

                hom_aa = batch["homolog_aa_u8"][:, :, :l_q_max].to(torch.long)  # [B, K_hom, L_q]
                hom_valid = batch["homolog_valid"].to(torch.bool)  # [B, K_hom]
                k_hom_max = int(hom_aa.shape[1])

                cond_hom_list: list[np.ndarray | None] = []
                if target_mode is CalibTargetMode.HOMOLOG:
                    for hk in range(k_hom_max):
                        if bool(hom_valid[:, hk].any().item()):
                            c_hk = potts_conditional_logits(h_f, j_f, nbr_q, q_em, hom_aa[:, hk, :]).cpu().numpy()
                            cond_hom_list.append(c_hk)
                        else:
                            cond_hom_list.append(None)

                for b_i, smp in enumerate(batch_samples):
                    lq = int(smp.query_len)
                    cell_i = batch_cells[b_i]
                    wi_prot = float(batch_w_imp[b_i])
                    wt_seq = np.asarray(smp.aa_u8[:lq], dtype=np.int64)
                    wt_ok = (wt_seq >= 0) & (wt_seq < NUM_AA_CHANNELS)

                    if cond_wt is not None and np.any(wt_ok):
                        cw = cond_wt[b_i, :lq][wt_ok]
                        yw = wt_seq[wt_ok]
                        n_wt = int(cw.shape[0])
                        if target_mode is CalibTargetMode.WT:
                            potts_l.append(cw.astype(np.float32, copy=False))
                            potts_y.append(yw)
                            potts_wi.append(np.full((n_wt,), wi_prot, dtype=np.float64))
                            potts_wu.append(np.ones((n_wt,), dtype=np.float64))
                            n_used += 1
                            c_counts[cell_i] += 1
                            c_mass[cell_i] += wi_prot
                        else:
                            wt_l.append(cw.astype(np.float32, copy=False))
                            wt_y.append(yw)
                            wt_wi.append(np.full((n_wt,), wi_prot, dtype=np.float64))
                            wt_wu.append(np.ones((n_wt,), dtype=np.float64))

                    if target_mode is CalibTargetMode.HOMOLOG:
                        # Count valid homolog slots for this protein (1/K_p normalization!)
                        h_v_b = np.asarray(smp.homolog_valid, dtype=np.bool_)
                        h_aa_b = np.asarray(smp.homolog_aa_u8[:, :lq], dtype=np.int64)
                        valid_k_slots: list[tuple[int, np.ndarray]] = []
                        for hk in range(min(k_hom_max, len(h_v_b))):
                            if not bool(h_v_b[hk]) or cond_hom_list[hk] is None:
                                continue
                            mask_k = (h_aa_b[hk] >= 0) & (h_aa_b[hk] < NUM_AA_CHANNELS)
                            if np.any(mask_k):
                                valid_k_slots.append((hk, mask_k))
                        if not valid_k_slots:
                            n_skip += 1
                        else:
                            k_p = float(len(valid_k_slots))
                            inv_kp = 1.0 / k_p
                            for hk, mask_k in valid_k_slots:
                                c_hk_arr = cond_hom_list[hk]
                                assert c_hk_arr is not None
                                ch = c_hk_arr[b_i, :lq][mask_k]
                                yh = h_aa_b[hk][mask_k]
                                n_h = int(ch.shape[0])
                                potts_l.append(ch.astype(np.float32, copy=False))
                                potts_y.append(yh)
                                potts_wi.append(np.full((n_h,), wi_prot * inv_kp, dtype=np.float64))
                                potts_wu.append(np.full((n_h,), inv_kp, dtype=np.float64))
                            n_used += 1
                            c_counts[cell_i] += 1
                            c_mass[cell_i] += wi_prot

                    # Indel HMM diagnostic slice
                    hv = np.asarray(smp.indel_hmm_valid[:lq], dtype=np.int64)
                    if np.any(hv != 0):
                        hmm_l.append(hmm_f[b_i, :lq].astype(np.float32, copy=False))
                        hmm_q.append(np.asarray(smp.indel_hmm_trans[:lq], dtype=np.float32))
                        hmm_v.append(hv)
                        hmm_wi.append(np.full((lq,), wi_prot, dtype=np.float64))
            else:
                assert isinstance(model, EvoTowerV6)
                batch_cpu = collate_evo_v6_batch(batch_samples)
                batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch_cpu.items()
                }
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model(batch, return_aux=False, materialize_dense_j=False)

                res_mask_raw = batch["res_mask"].to(torch.bool)
                bsz_b, seq_len_b = res_mask_raw.shape
                n_pad = bsz_b * seq_len_b
                res_mask_f = res_mask_raw.reshape(n_pad)
                b_idx_t = (
                    torch.arange(bsz_b, device=device, dtype=torch.long)
                    .unsqueeze(1)
                    .expand(bsz_b, seq_len_b)
                    .reshape(n_pad)
                )
                batch_id = torch.where(res_mask_f, b_idx_t, torch.full_like(b_idx_t, bsz_b))
                h_f = out.h_i.to(torch.float32).reshape(n_pad, NUM_AA_CHANNELS)
                hop_w = (
                    out.hopfield_w.to(torch.float32).reshape(n_pad, NUM_AA_CHANNELS, -1)
                    if out.hopfield_w is not None
                    else None
                )
                hop_g = (
                    torch.zeros_like(out.hopfield_gamma_eff)
                    if (drop_hopfield and out.hopfield_gamma_eff is not None)
                    else out.hopfield_gamma_eff
                )
                hom_aa = batch["homolog_aa_u8"].to(torch.long).transpose(0, 1).reshape(-1, n_pad)  # [K_hom, B*L]
                assert out.j_u_dc is not None and out.j_c_p is not None
                cond_hom_all = (
                    _packed_lowrank_and_gdca_cond_logits(
                        h_i=h_f,
                        j_u_dc=out.j_u_dc.to(torch.float32),
                        j_c_p=out.j_c_p.to(torch.float32),
                        pair_u=batch["pair_u"].to(torch.long),
                        pair_v=batch["pair_v"].to(torch.long),
                        seqs=hom_aa,
                        res_mask=res_mask_f,
                        hopfield_w=hop_w,
                        hopfield_gamma_eff=hop_g,
                        batch_id=batch_id,
                        num_proteins=bsz_b,
                        gdca_u=batch["gdca_u"].to(torch.long) if out.gdca_pair_scale_eff is not None else None,
                        gdca_v=batch["gdca_v"].to(torch.long) if out.gdca_pair_scale_eff is not None else None,
                        gdca_j=batch["gdca_j"].to(torch.float32) if out.gdca_pair_scale_eff is not None else None,
                        gdca_scale_eff=out.gdca_pair_scale_eff,
                    )
                    .reshape(-1, bsz_b, seq_len_b, NUM_AA_CHANNELS)
                    .cpu()
                    .numpy()
                )
                hmm_f = out.indel_hmm_logits.to(torch.float32).cpu().numpy()
                k_hom_max = int(cond_hom_all.shape[0])

                for b_i, smp in enumerate(batch_samples):
                    lq = int(smp.seq_len)
                    cell_i = batch_cells[b_i]
                    wi_prot = float(batch_w_imp[b_i])
                    h_v_b = np.asarray(smp.homolog_valid, dtype=np.bool_)
                    h_aa_b = np.asarray(smp.homolog_aa_u8[:, :lq], dtype=np.int64)
                    valid_k_slots = []
                    for hk in range(min(k_hom_max, len(h_v_b))):
                        if not bool(h_v_b[hk]):
                            continue
                        mask_k = (h_aa_b[hk] >= 0) & (h_aa_b[hk] < NUM_AA_CHANNELS)
                        if np.any(mask_k):
                            valid_k_slots.append((hk, mask_k))
                    if not valid_k_slots:
                        n_skip += 1
                    else:
                        inv_kp = 1.0 / float(len(valid_k_slots))
                        for hk, mask_k in valid_k_slots:
                            ch = cond_hom_all[hk, b_i, :lq][mask_k]
                            yh = h_aa_b[hk][mask_k]
                            n_h = int(ch.shape[0])
                            potts_l.append(ch.astype(np.float32, copy=False))
                            potts_y.append(yh)
                            potts_wi.append(np.full((n_h,), wi_prot * inv_kp, dtype=np.float64))
                            potts_wu.append(np.full((n_h,), inv_kp, dtype=np.float64))
                        n_used += 1
                        c_counts[cell_i] += 1
                        c_mass[cell_i] += wi_prot

                    hv = np.asarray(smp.indel_hmm_valid[:lq], dtype=np.int64)
                    if np.any(hv != 0):
                        hmm_l.append(hmm_f[b_i, :lq].astype(np.float32, copy=False))
                        hmm_q.append(np.asarray(smp.indel_hmm_trans[:lq], dtype=np.float32))
                        hmm_v.append(hv)
                        hmm_wi.append(np.full((lq,), wi_prot, dtype=np.float64))

            potts_pack = (
                (
                    np.concatenate(potts_l, axis=0),
                    np.concatenate(potts_y, axis=0),
                    np.concatenate(potts_wi, axis=0),
                    np.concatenate(potts_wu, axis=0),
                )
                if potts_l
                else None
            )
            wt_pack = (
                (
                    np.concatenate(wt_l, axis=0),
                    np.concatenate(wt_y, axis=0),
                    np.concatenate(wt_wi, axis=0),
                    np.concatenate(wt_wu, axis=0),
                )
                if wt_l
                else None
            )
            hmm_pack = (
                (
                    np.concatenate(hmm_l, axis=0),
                    np.concatenate(hmm_q, axis=0),
                    np.concatenate(hmm_v, axis=0),
                    np.concatenate(hmm_wi, axis=0),
                )
                if hmm_l
                else None
            )
            return _ExtractedBatchPayload(potts_pack, wt_pack, hmm_pack, n_used, n_skip, c_counts, c_mass)

        for s_idx, r_idx in val_indices:
            view = corpus[shard_offsets[s_idx] + r_idx]
            flags = int(view.record["aux_flags"])
            has_3d = (flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
            has_msa = (flags & int(AuxPresenceFlags.HAS_MSA)) != 0
            if (is_s3d and not has_3d) or ((not is_s3d) and not has_msa):
                skipped_accum += 1
                del view
                continue

            stratum_u8 = int(view.record["stratum"])
            n_eff_full = float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
            seq_len = int(view.record["seq_len"])
            c_idx = option_a_cell_index(stratum_u8, n_eff_full, seq_len)
            w_imp = float(cell_weights[c_idx])

            if is_s3d:
                assert isinstance(model.cfg, Struct3dTowerV4Config)
                smp: Any = build_struct3d_v2_sample_numpy(
                    view,
                    is_training=False,
                    model_cfg=model.cfg,
                    dropout_cfg=drop_cfg,
                    partner_dropout_prob=0.0,
                    pocket_dropout_prob=0.0,
                )
                tok = int(smp.query_len + smp.partner_len)
            else:
                assert isinstance(model.cfg, EvoTowerV6Config)
                smp = build_evo_v6_sample_numpy(
                    view,
                    is_training=False,
                    model_cfg=model.cfg,
                    dropout_cfg=drop_cfg,
                    homolog_k_sub=int(homolog_k_sub),
                )
                tok = int(smp.seq_len)
            del view

            next_max = max(cur_max_tok, tok)
            if batch_samples and (
                len(batch_samples) >= max_batch_size or (len(batch_samples) + 1) * next_max > max_tokens
            ):
                yield _flush_batch()
                batch_samples.clear()
                batch_cells.clear()
                batch_w_imp.clear()
                cur_max_tok = 0

            batch_samples.append(smp)
            batch_cells.append(c_idx)
            batch_w_imp.append(w_imp)
            cur_max_tok = max(cur_max_tok, tok)

        if batch_samples or skipped_accum > 0:
            yield _flush_batch()


# ---------------------------------------------------------------------------
# Main Calibration Driver
# ---------------------------------------------------------------------------


def calibrate_pvvep08_temperature(
    *,
    checkpoint_path: str | Path,
    shards_dir: str | Path,
    fold_override_path: str | Path,
    val_fold: int = 1,
    target_mode: CalibTargetMode | str = CalibTargetMode.HOMOLOG,
    drop_hopfield: bool = False,
    use_raw_weights: bool = False,
    device_str: str = "auto",
    amp_mode: str = "bf16",
    max_val_samples: int | None = None,
    max_tokens: int = 16_384,
    max_batch_size: int = 16,
    homolog_k_sub: int = 8,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
    in_ram_max_sites: int = DEFAULT_IN_RAM_MAX_SITES,
) -> dict[str, Any]:
    """Runs Option-A 48-cell importance-weighted unsupervised temperature calibration on `val_fold`."""
    t0 = time.perf_counter()
    t_mode = target_mode if isinstance(target_mode, CalibTargetMode) else CalibTargetMode(str(target_mode).lower())
    if not (0.0 < float(min_temp) < float(max_temp) <= float(PVVEP07_MAX_POTTS_TEMP)):
        raise ValueError(
            f"Temperature bounds must satisfy 0 < min_temp < max_temp <= {PVVEP07_MAX_POTTS_TEMP}, "
            f"got ({min_temp}, {max_temp})"
        )

    cp = Path(checkpoint_path)
    sd_dir = Path(shards_dir)
    fo_path = Path(fold_override_path)

    fo = load_fold_override(fo_path, expected_num_folds=None)
    cell_weights, cell_meta = load_option_a_cell_weights(fo_path)
    _, val_indices = _collect_val_record_indices(sd_dir, fo, val_fold, max_val_samples)

    model, device, model_meta = load_v2_tower_checkpoint_for_eval(
        cp,
        use_raw_weights=use_raw_weights,
        device_str=device_str,
        amp_mode=amp_mode,
    )
    arch = str(model_meta["model_arch"])
    if arch not in (STRUCT3D_V4_MODEL_ARCH, EVO_V6_MODEL_ARCH):
        raise ValueError(
            f"calibrate_temp_v8 requires {STRUCT3D_V4_MODEL_ARCH!r} or {EVO_V6_MODEL_ARCH!r} checkpoint, got {arch!r}"
        )
    if arch == EVO_V6_MODEL_ARCH and t_mode is CalibTargetMode.WT:
        raise ValueError(
            "INV-V2-ANTI-COPY-3 violation: EvoTowerV6 temperature calibration cannot use --target wt "
            "(WT is leaked into MSA profiles); use --target homolog."
        )

    amp_enabled = (amp_mode == "bf16") and (device.type == "cuda")
    compute_wt_diag = (arch == STRUCT3D_V4_MODEL_ARCH) and (t_mode is CalibTargetMode.HOMOLOG)
    beta_grid = make_beta_grid(min_temp=min_temp, max_temp=max_temp)

    def _run_batch_stream() -> Iterator[_ExtractedBatchPayload]:
        assert isinstance(model, (Struct3dTowerV4, EvoTowerV6))
        return _iter_calibrated_batches(
            model=model,
            model_arch=arch,
            device=device,
            shards_dir=sd_dir,
            val_indices=val_indices,
            cell_weights=cell_weights,
            target_mode=t_mode,
            drop_hopfield=bool(drop_hopfield),
            amp_enabled=amp_enabled,
            max_tokens=max_tokens,
            max_batch_size=max_batch_size,
            homolog_k_sub=homolog_k_sub,
            compute_wt_diag=compute_wt_diag,
        )

    # Pass 1: collect in-RAM while <= in_ram_max_sites, spilling cleanly to O(1) StreamingGridAccumulator if exceeded.
    in_ram_potts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = []
    in_ram_wt: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = [] if compute_wt_diag else None
    in_ram_hmm: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = []

    potts_stream: _PottsGridStream | None = None
    wt_stream: _PottsGridStream | None = None
    hmm_stream: _HmmGridStream | None = None

    total_potts_sites = 0
    total_wt_sites = 0
    total_hmm_sites = 0
    num_proteins = 0
    num_skipped = 0
    cell_counts = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.int64)
    cell_mass = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.float64)

    for payload in _run_batch_stream():
        num_proteins += payload.num_proteins_used
        num_skipped += payload.num_proteins_skipped
        cell_counts += payload.cell_protein_counts
        cell_mass += payload.cell_weight_mass

        if payload.potts is not None:
            total_potts_sites += int(payload.potts[0].shape[0])
            if in_ram_potts is not None:
                in_ram_potts.append(payload.potts)
                if total_potts_sites > int(in_ram_max_sites):
                    potts_stream = _PottsGridStream.create(beta_grid)
                    for ch in in_ram_potts:
                        potts_stream.update(*ch)
                    in_ram_potts = None
            else:
                assert potts_stream is not None
                potts_stream.update(*payload.potts)

        if payload.wt_diag is not None:
            total_wt_sites += int(payload.wt_diag[0].shape[0])
            if in_ram_wt is not None:
                in_ram_wt.append(payload.wt_diag)
                if total_wt_sites > int(in_ram_max_sites):
                    wt_stream = _PottsGridStream.create(beta_grid)
                    for ch in in_ram_wt:
                        wt_stream.update(*ch)
                    in_ram_wt = None
            elif wt_stream is not None:
                wt_stream.update(*payload.wt_diag)

        if payload.hmm is not None:
            total_hmm_sites += int(payload.hmm[0].shape[0])
            if in_ram_hmm is not None:
                in_ram_hmm.append(payload.hmm)
                if total_hmm_sites > int(in_ram_max_sites):
                    hmm_stream = _HmmGridStream.create(beta_grid)
                    for ch in in_ram_hmm:
                        hmm_stream.update(*ch)
                    in_ram_hmm = None
            elif hmm_stream is not None:
                hmm_stream.update(*payload.hmm)

    if total_potts_sites == 0:
        raise ValueError(
            f"Calibration on val_fold={val_fold} ({arch}, target={t_mode.value}) yielded 0 valid Potts sites "
            f"(used={num_proteins}, skipped={num_skipped})"
        )

    # Resolve auxiliary diagnostics independently of whether primary Potts spilled (never drop spilled sub-streams)
    wt_diag_res: dict[str, Any] | None = None
    wt_bw: float | None = None
    wt_bu: float | None = None
    if in_ram_wt is not None:
        if len(in_ram_wt) > 0:
            wt_diag_res = solve_potts_temp_from_chunks(in_ram_wt, min_temp=min_temp, max_temp=max_temp)
            in_ram_wt.clear()
    elif wt_stream is not None and wt_stream.w_mass > 0.0:
        wt_bw, _ = solve_beta_from_grid_hermite(
            beta_grid, wt_stream.w_g / wt_stream.w_mass, wt_stream.w_h / wt_stream.w_mass
        )
        wt_bu, _ = solve_beta_from_grid_hermite(
            beta_grid, wt_stream.u_g / wt_stream.u_mass, wt_stream.u_h / wt_stream.u_mass
        )

    t_hmm_val: float | None = None
    t_hmm_obs: int = 0
    hmm_bh: float | None = None
    if in_ram_hmm is not None:
        t_hmm_val, t_hmm_obs = solve_hmm_temp_from_chunks(in_ram_hmm, min_temp=min_temp, max_temp=max_temp)
        in_ram_hmm.clear()
    elif hmm_stream is not None and hmm_stream.num_obs > 0 and hmm_stream.w_mass > 0.0:
        hmm_bh, _ = solve_beta_from_grid_hermite(
            beta_grid, hmm_stream.w_g / hmm_stream.w_mass, hmm_stream.w_h / hmm_stream.w_mass
        )
        t_hmm_val = float(1.0 / hmm_bh)
        t_hmm_obs = int(hmm_stream.num_obs)

    # Solve primary Potts temperature
    if in_ram_potts is not None:
        potts_res = solve_potts_temp_from_chunks(in_ram_potts, min_temp=min_temp, max_temp=max_temp)
        in_ram_potts.clear()
    else:
        assert potts_stream is not None
        bw, bw_bnd = solve_beta_from_grid_hermite(
            beta_grid, potts_stream.w_g / potts_stream.w_mass, potts_stream.w_h / potts_stream.w_mass
        )
        bu, bu_bnd = solve_beta_from_grid_hermite(
            beta_grid, potts_stream.u_g / potts_stream.u_mass, potts_stream.u_h / potts_stream.u_mass
        )

        # Causal Pass 2 (and optional Pass 3 Newton refinement if |g/H| >= 1e-6)
        b_lo = 1.0 / float(max_temp)
        b_hi = 1.0 / float(min_temp)
        passes_used = 1
        max_step = 0.0
        wn_ts = un_ts = 0.0
        w_ece_ts = u_ece_ts = 0.0
        for pass_num in (2, 3):
            passes_used = pass_num
            w_nll_s = w_g_s = w_h_s = w_m_s = 0.0
            u_nll_s = u_g_s = u_h_s = u_m_s = 0.0
            w_ebw = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
            w_ebc = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
            w_eba = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
            u_ebw = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
            u_ebc = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
            u_eba = np.zeros((DEFAULT_ECE_BINS,), dtype=np.float64)
            hmm_g_s = hmm_h_s = hmm_m_s = 0.0

            for payload in _run_batch_stream():
                if payload.potts is not None:
                    lg, yy, wi, wu = payload.potts
                    wn, wg, wh, wm = _potts_nll_grad_hess_batch_np(lg, yy, wi, bw)
                    w_nll_s += wn
                    w_g_s += wg
                    w_h_s += wh
                    w_m_s += wm
                    un, ug, uh, um = _potts_nll_grad_hess_batch_np(lg, yy, wu, bu)
                    u_nll_s += un
                    u_g_s += ug
                    u_h_s += uh
                    u_m_s += um
                    _ece_accum_potts_batch_np(lg, yy, wi, bw, w_ebw, w_ebc, w_eba)
                    _ece_accum_potts_batch_np(lg, yy, wu, bu, u_ebw, u_ebc, u_eba)
                if hmm_bh is not None and payload.hmm is not None:
                    _, hg, hh, hm, _ = _hmm_convex_nll_grad_hess_batch_np(*payload.hmm, hmm_bh)
                    hmm_g_s += hg
                    hmm_h_s += hh
                    hmm_m_s += hm

            wn_ts = w_nll_s / max(w_m_s, 1.0e-12)
            un_ts = u_nll_s / max(u_m_s, 1.0e-12)
            w_ece_ts = _finalize_ece(w_ebw, w_ebc, w_eba)
            u_ece_ts = _finalize_ece(u_ebw, u_ebc, u_eba)

            step_w = 0.0 if (bw_bnd or w_h_s <= 1.0e-15) else abs(w_g_s / w_h_s)
            step_u = 0.0 if (bu_bnd or u_h_s <= 1.0e-15) else abs(u_g_s / u_h_s)
            max_step = max(step_w, step_u)
            if hmm_bh is not None and hmm_h_s > 1.0e-15:
                hmm_bh = min(max(hmm_bh - hmm_g_s / hmm_h_s, b_lo), b_hi)
                t_hmm_val = float(1.0 / hmm_bh)
            if max_step < 1.0e-6 or pass_num == 3:
                break
            if not bw_bnd and w_h_s > 1.0e-15:
                bw = min(max(bw - w_g_s / w_h_s, b_lo), b_hi)
            if not bu_bnd and u_h_s > 1.0e-15:
                bu = min(max(bu - u_g_s / u_h_s, b_lo), b_hi)

        # Exact T=1.0 NLL accumulated directly in Pass 1 (independent of asymmetric min_temp/max_temp grid)
        wn_t1 = float(potts_stream.w_nll_t1_sum / max(potts_stream.w_mass, 1.0e-12))
        un_t1 = float(potts_stream.u_nll_t1_sum / max(potts_stream.u_mass, 1.0e-12))
        potts_res = {
            "solver_mode": f"streaming_o1_pass{passes_used}",
            "num_sites": int(total_potts_sites),
            "weighted_t_star": float(1.0 / bw),
            "unweighted_t_star": float(1.0 / bu),
            "converged_at_boundary": bool(bw_bnd or bu_bnd),
            "weighted_converged_at_boundary": bool(bw_bnd),
            "unweighted_converged_at_boundary": bool(bu_bnd),
            "max_newton_step": float(max_step),
            "weighted_nll_t1": wn_t1,
            "weighted_nll_tstar": float(wn_ts),
            "unweighted_nll_t1": un_t1,
            "unweighted_nll_tstar": float(un_ts),
            "weighted_ece_t1": float(_finalize_ece(potts_stream.w_ece_bw, potts_stream.w_ece_bc, potts_stream.w_ece_ba)),
            "weighted_ece_tstar": float(w_ece_ts),
            "unweighted_ece_t1": float(_finalize_ece(potts_stream.u_ece_bw, potts_stream.u_ece_bc, potts_stream.u_ece_ba)),
            "unweighted_ece_tstar": float(u_ece_ts),
        }

    if wt_diag_res is None and wt_bw is not None and wt_bu is not None:
        wt_diag_res = {
            "solver_mode": "streaming_o1_pass1_hermite",
            "num_sites": int(total_wt_sites),
            "weighted_t_star": float(1.0 / wt_bw),
            "unweighted_t_star": float(1.0 / wt_bu),
        }

    cell_diagnostics = []
    for c_i in range(OPTION_A_NUM_CELLS):
        s_lbl, n_lbl, l_lbl = option_a_cell_labels(c_i)
        cell_diagnostics.append(
            {
                "cell_index": c_i,
                "stratum": s_lbl,
                "neff_bin": n_lbl,
                "seq_len_bin": l_lbl,
                "importance_weight": float(cell_weights[c_i]),
                "expected_val_count": int(cell_meta[c_i].get("val_count", 0)),
                "calibrated_proteins": int(cell_counts[c_i]),
                "effective_weight_mass": float(cell_mass[c_i]),
            }
        )

    receipt: dict[str, Any] = {
        "schema_version": CALIB_SCHEMA_VERSION,
        "model_arch": arch,
        "checkpoint_path": str(cp),
        "weights_source": model_meta.get("weights_source"),
        "epoch": model_meta.get("epoch"),
        "fold_override_path": str(fo_path),
        "fold_override_sha256": fo.sha256_hex,
        "val_fold": int(val_fold),
        "target_mode": t_mode.value,
        "drop_hopfield": bool(drop_hopfield),
        "num_proteins": int(num_proteins),
        "num_skipped_proteins": int(num_skipped),
        "populated_cells": int(np.sum(cell_counts > 0)),
        **potts_res,
        "t_hmm_diagnostic": t_hmm_val,
        "t_hmm_num_obs": int(t_hmm_obs),
        "wt_diagnostic": wt_diag_res,
        "elapsed_secs": round(time.perf_counter() - t0, 3),
        "cell_diagnostics": cell_diagnostics,
    }
    return receipt


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Option-A 48-cell importance-weighted unsupervised Potts temperature calibration for PVVEP08"
    )
    ap.add_argument("--checkpoint", required=True, help="Path to Struct3dTowerV4 or EvoTowerV6 checkpoint (.pt)")
    ap.add_argument("--shards-dir", required=True, help="Path to PVVSHD04 training shard directory")
    ap.add_argument("--fold-override", required=True, help="Path to Option-A fold_override_v3.json")
    ap.add_argument("--val-fold", type=int, default=1, help="Held-out validation fold (default: 1)")
    ap.add_argument(
        "--target",
        choices=("homolog", "wt"),
        default="homolog",
        help="Unsupervised Potts target distribution (default: homolog; wt forbidden on EvoTowerV6)",
    )
    ap.add_argument(
        "--drop-hopfield",
        action="store_true",
        help="EvoTowerV6: zero hopfield_gamma_eff during calibration to match --drop-hopfield export",
    )
    ap.add_argument("--use-raw-weights", action="store_true", help="Calibrate raw weights instead of EMA shadows")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    ap.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on validation proteins (for CPU smoke)")
    ap.add_argument("--max-tokens", type=int, default=16_384)
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--homolog-k-sub", type=int, default=8)
    ap.add_argument("--in-ram-max-sites", type=int, default=DEFAULT_IN_RAM_MAX_SITES)
    ap.add_argument("--out-json", required=True, help="Output JSON receipt path (e.g. calib_temp_s3d.json)")
    return ap


def _cli() -> None:
    args = _build_arg_parser().parse_args()
    receipt = calibrate_pvvep08_temperature(
        checkpoint_path=args.checkpoint,
        shards_dir=args.shards_dir,
        fold_override_path=args.fold_override,
        val_fold=args.val_fold,
        target_mode=CalibTargetMode(args.target),
        drop_hopfield=bool(args.drop_hopfield),
        use_raw_weights=bool(args.use_raw_weights),
        device_str=args.device,
        amp_mode=args.amp,
        max_val_samples=args.max_val_samples,
        max_tokens=args.max_tokens,
        max_batch_size=args.max_batch_size,
        homolog_k_sub=args.homolog_k_sub,
        in_ram_max_sites=args.in_ram_max_sites,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(out_p, (json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    summary = {k: v for k, v in receipt.items() if k != "cell_diagnostics"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
