# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` Option-A 48-cell bins, importance weights, and convex Potts/Indel-HMM math."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from ..constants import NO_OFFSET, NUM_AA_CHANNELS, PVVEP08_MAX_POTTS_TEMP, CellId48, MsaDepthTier, VepCorpusStratum
from ..data.fold_override import FoldOverrideMap
from ..data.shards import PvvshdCorpus

OPTION_A_NUM_CELLS: Final[int] = 48
DEFAULT_MIN_TEMP: Final[float] = 0.1
DEFAULT_MAX_TEMP: Final[float] = float(PVVEP08_MAX_POTTS_TEMP)
DEFAULT_GRID_POINTS: Final[int] = 49
DEFAULT_ECE_BINS: Final[int] = 15
_PROB_CLAMP_EPS: Final[float] = 1.0e-7
_STRATUM_LABELS: Final[tuple[str, str, str]] = ("pdb100", "afdb_swissprot", "msa_only")
_NEFF_LABELS: Final[tuple[str, str, str, str]] = ("<10", "10..64", "64..256", ">=256")
_SEQLEN_LABELS: Final[tuple[str, str, str, str]] = ("<150", "150..300", "300..600", ">=600")


def option_a_stratum_index(stratum_u8: int) -> int:
    s = int(stratum_u8)
    if s == int(VepCorpusStratum.PDB100):
        return 0
    if s == int(VepCorpusStratum.AFDB_SWISSPROT):
        return 1
    if s == int(VepCorpusStratum.MSA_ONLY):
        return 2
    raise ValueError(f"Unknown VepCorpusStratum u8={stratum_u8!r} (expected 1=pdb100, 2=afdb_swissprot, 3=msa_only)")


def option_a_neff_bin_index(n_eff_full: float) -> int:
    val = float(n_eff_full)
    if (not math.isfinite(val)) or val < 10.0:
        return 0
    if val < 64.0:
        return 1
    return 2 if val < 256.0 else 3


def option_a_seq_len_bin_index(seq_len: int) -> int:
    n = int(seq_len)
    if n < 150:
        return 0
    if n < 300:
        return 1
    return 2 if n < 600 else 3


def option_a_cell_index(stratum_u8: int, n_eff_full: float, seq_len: int) -> CellId48:
    return CellId48(option_a_stratum_index(stratum_u8) * 16 + option_a_neff_bin_index(n_eff_full) * 4 + option_a_seq_len_bin_index(seq_len))


def option_a_cell_labels(cell_idx: int) -> tuple[str, str, str]:
    ci = int(cell_idx)
    if not (0 <= ci < OPTION_A_NUM_CELLS):
        raise ValueError(f"cell_idx must be in 0..47, got {cell_idx}")
    rem = ci % 16
    return (_STRATUM_LABELS[ci // 16], _NEFF_LABELS[rem // 4], _SEQLEN_LABELS[rem % 4])


def load_option_a_cell_weights(fold_override_path: str | Path) -> tuple[NDArray[np.float64], list[dict[str, Any]]]:
    p = Path(fold_override_path)
    oas = json.loads(p.read_text(encoding="utf-8")).get("option_a_summary")
    if not isinstance(oas, dict) or not isinstance(oas.get("cells"), list):
        raise ValueError(f"fold-override {p} missing 'option_a_summary.cells' required for 48-cell calibration")
    cells = oas["cells"]
    if len(cells) != OPTION_A_NUM_CELLS:
        raise ValueError(f"Expected {OPTION_A_NUM_CELLS} Option-A cells in {p}, got {len(cells)}")
    weights = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.float64)
    for expected_idx, cell in enumerate(cells):
        c_idx = int(cell.get("cell_index", -1))
        if c_idx != expected_idx:
            raise ValueError(f"Option-A cells[{expected_idx}] has cell_index={c_idx}")
        if (cell.get("stratum"), cell.get("neff_bin"), cell.get("seq_len_bin")) != option_a_cell_labels(c_idx):
            raise ValueError(f"Option-A cell[{c_idx}] label mismatch")
        w = float(cell.get("importance_weight", float("nan")))
        if (not math.isfinite(w)) or w < 0.0:
            raise ValueError(f"Option-A cell[{c_idx}] invalid importance_weight={w!r}")
        weights[c_idx] = w
    return weights, list(cells)


def potts_nll_grad_hess_dual_weights_np(
    logits: NDArray[np.float32] | NDArray[np.float64], targets: NDArray[np.int64],
    w_imp: NDArray[np.float64], w_unw: NDArray[np.float64], beta: float,
) -> tuple[float, float, float, float, float, float]:
    """Fused single-softmax Potts `(nll, g, H)` for importance and uniform weights."""
    if logits.shape[0] == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(targets, dtype=np.int64)
    wi, wu = np.asarray(w_imp, dtype=np.float64), np.asarray(w_unw, dtype=np.float64)
    bz = z * float(beta)
    z_max = np.max(bz, axis=-1, keepdims=True)
    exp_s = np.exp(bz - z_max)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    probs = exp_s / sum_exp
    z_y = z[np.arange(z.shape[0]), y]
    nll_i = z_max[:, 0] + np.log(sum_exp[:, 0]) - float(beta) * z_y
    ez_i = np.sum(probs * z, axis=-1)
    var_i = np.maximum(np.sum(probs * (z * z), axis=-1) - ez_i * ez_i, 0.0)
    g_i = ez_i - z_y
    return (float(np.dot(wi, nll_i)), float(np.dot(wi, g_i)), float(np.dot(wi, var_i)),
            float(np.dot(wu, nll_i)), float(np.dot(wu, g_i)), float(np.dot(wu, var_i)))


def ece_accum_np(
    logits: NDArray[np.float32] | NDArray[np.float64], targets: NDArray[np.int64], weights: NDArray[np.float64],
    beta: float, bw: NDArray[np.float64], bc: NDArray[np.float64], ba: NDArray[np.float64],
) -> None:
    if logits.shape[0] == 0:
        return
    z = np.asarray(logits, dtype=np.float64) * float(beta)
    exp_s = np.exp(z - np.max(z, axis=-1, keepdims=True))
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    conf, correct = np.max(probs, axis=-1), (np.argmax(probs, axis=-1) == targets).astype(np.float64)
    b_idx = np.clip((conf * float(bw.shape[0])).astype(np.int64), 0, int(bw.shape[0]) - 1)
    np.add.at(bw, b_idx, weights)
    np.add.at(bc, b_idx, weights * conf)
    np.add.at(ba, b_idx, weights * correct)


def finalize_ece(bw: NDArray[np.float64], bc: NDArray[np.float64], ba: NDArray[np.float64]) -> float:
    tot = float(np.sum(bw))
    return float(np.sum(np.abs(ba[bw > 0.0] - bc[bw > 0.0])) / tot) if tot > 0.0 else 0.0


def hmm_convex_nll_grad_hess_np(
    hmm_logits: NDArray[np.float32] | NDArray[np.float64], hmm_targets: NDArray[np.float32] | NDArray[np.float64],
    hmm_valid: NDArray[np.int64], weights: NDArray[np.float64], beta: float,
) -> tuple[float, float, float, float, int]:
    """Provably convex 3-term Indel-HMM `(nll, g, H, w_tot, n_obs)` over `{1&4, 2, 8}`."""
    if hmm_logits.shape[0] == 0:
        return (0.0, 0.0, 0.0, 0.0, 0)
    z, q_raw = np.asarray(hmm_logits, dtype=np.float64), np.asarray(hmm_targets, dtype=np.float64)
    v, w = np.asarray(hmm_valid, dtype=np.int64), np.asarray(weights, dtype=np.float64)
    fin_z = np.all(np.isfinite(z), axis=-1) & np.isfinite(w) & (w > 0.0)
    q = np.clip(np.where(np.isfinite(q_raw), q_raw, 0.0), 0.0, 1.0)
    nll_tot = g_tot = h_tot = w_tot = 0.0
    n_obs = 0

    ok_m = ((v & 1) != 0) & ((v & 4) != 0) & fin_z & np.isfinite(q_raw[:, 0]) & np.isfinite(q_raw[:, 2])
    if np.any(ok_m):
        zm, qm, wm = z[ok_m], q[ok_m], w[ok_m]
        z_md, z_mi, q_md, q_mi = zm[:, 0], zm[:, 2], np.clip(qm[:, 0], 0.0, 1.0), np.clip(qm[:, 2], 0.0, 1.0)
        q_sum = q_md + q_mi
        over = q_sum > 1.0
        if np.any(over):
            den = np.maximum(q_sum, _PROB_CLAMP_EPS)
            q_md, q_mi = np.where(over, q_md / den, q_md), np.where(over, q_mi / den, q_mi)
        b1, b2 = float(beta) * z_md, float(beta) * z_mi
        m_max = np.maximum(np.maximum(0.0, b1), b2)
        e0, e1, e2 = np.exp(-m_max), np.exp(b1 - m_max), np.exp(b2 - m_max)
        s_e = e0 + e1 + e2
        p1, p2 = e1 / s_e, e2 / s_e
        ez = p1 * z_md + p2 * z_mi
        q_dot_z = q_md * z_md + q_mi * z_mi
        nll_tot += float(np.dot(wm, m_max + np.log(s_e) - float(beta) * q_dot_z))
        g_tot += float(np.dot(wm, ez - q_dot_z))
        h_tot += float(np.dot(wm, np.maximum(p1 * z_md * z_md + p2 * z_mi * z_mi - ez * ez, 0.0)))
        w_tot += float(np.sum(wm))
        n_obs += int(np.sum(ok_m))

    for bit_val, col_idx in ((2, 1), (8, 3)):
        ok = ((v & bit_val) != 0) & fin_z & np.isfinite(q_raw[:, col_idx])
        if np.any(ok):
            zb, qb, wb = z[ok, col_idx], q[ok, col_idx], w[ok]
            bz = float(beta) * zb
            sp = np.where(bz > 0.0, bz + np.log1p(np.exp(-bz)), np.log1p(np.exp(bz)))
            sig = np.where(bz >= 0.0, 1.0 / (1.0 + np.exp(-bz)), np.exp(bz) / (1.0 + np.exp(bz)))
            nll_tot += float(np.dot(wb, sp - qb * bz))
            g_tot += float(np.dot(wb, (sig - qb) * zb))
            h_tot += float(np.dot(wb, sig * (1.0 - sig) * zb * zb))
            w_tot += float(np.sum(wb))
            n_obs += int(np.sum(ok))
    return (nll_tot, g_tot, h_tot, w_tot, n_obs)


def make_beta_grid(min_temp: float = DEFAULT_MIN_TEMP, max_temp: float = DEFAULT_MAX_TEMP, num_points: int = DEFAULT_GRID_POINTS) -> NDArray[np.float64]:
    return np.geomspace(1.0 / float(max_temp), 1.0 / float(min_temp), num=max(int(num_points), 5), dtype=np.float64)


def solve_beta_from_grid_hermite(beta_grid: NDArray[np.float64], g_arr: NDArray[np.float64], h_arr: NDArray[np.float64]) -> tuple[float, bool]:
    b, g, h = np.asarray(beta_grid, dtype=np.float64), np.asarray(g_arr, dtype=np.float64), np.maximum(np.asarray(h_arr, dtype=np.float64), 0.0)
    if g[0] >= 0.0:
        return (float(b[0]), True)
    if g[-1] <= 0.0:
        return (float(b[-1]), True)
    hi_i = min(max(int(np.searchsorted(g, 0.0, side="left")), 1), len(b) - 1)
    bl, br, gl, gr, hl, hr = float(b[hi_i - 1]), float(b[hi_i]), float(g[hi_i - 1]), float(g[hi_i]), float(h[hi_i - 1]), float(h[hi_i])
    if gl == 0.0:
        return (bl, False)
    if gr == 0.0:
        return (br, False)
    dx, a, c, fa = br - bl, bl, br, gl
    for _ in range(60):
        mid = 0.5 * (a + c)
        t = (mid - bl) / dx
        t2, t3 = t * t, t * t * t
        fm = (2.0 * t3 - 3.0 * t2 + 1.0) * gl + (t3 - 2.0 * t2 + t) * dx * hl + (-2.0 * t3 + 3.0 * t2) * gr + (t3 - t2) * dx * hr
        if abs(fm) < 1.0e-14 or (c - a) <= 1.0e-12 * max(1.0, mid):
            return (mid, False)
        if (fa <= 0.0 and fm <= 0.0) or (fa >= 0.0 and fm >= 0.0):
            a, fa = mid, fm
        else:
            c = mid
    return (0.5 * (a + c), False)


def solve_convex_beta_newton(
    eval_fn: Callable[[float], tuple[float, float, float]], *, min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP, init_beta: float = 1.0, tol: float = 1.0e-9, max_iter: int = 50,
) -> tuple[float, bool, float]:
    b_lo, b_hi = 1.0 / float(max_temp), 1.0 / float(min_temp)
    if eval_fn(b_lo)[1] >= 0.0:
        return (b_lo, True, 0.0)
    if eval_fn(b_hi)[1] <= 0.0:
        return (b_hi, True, 0.0)
    lo, hi, beta, last_step = b_lo, b_hi, min(max(float(init_beta), b_lo), b_hi), float("inf")
    for _ in range(max_iter):
        _, g, h = eval_fn(beta)
        if g < 0.0:
            lo = max(lo, beta)
        elif g > 0.0:
            hi = min(hi, beta)
        else:
            return (beta, False, 0.0)
        cand = (beta - g / h) if h > 1.0e-15 else 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        last_step, beta = abs(cand - beta), cand
        if last_step < tol or (hi - lo) < tol:
            break
    return (beta, False, last_step)


@dataclass(slots=True)
class PottsGridStream:
    beta_grid: NDArray[np.float64]
    w_g: NDArray[np.float64]
    w_h: NDArray[np.float64]
    u_g: NDArray[np.float64]
    u_h: NDArray[np.float64]
    w_ece: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    u_ece: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    w_mass: float = 0.0
    u_mass: float = 0.0
    w_nll_t1: float = 0.0
    u_nll_t1: float = 0.0

    @classmethod
    def create(cls, beta_grid: NDArray[np.float64]) -> PottsGridStream:
        n = int(beta_grid.shape[0])
        return cls(beta_grid, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                   (np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS)),
                   (np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS), np.zeros(DEFAULT_ECE_BINS)))

    def update(self, logits: NDArray[np.float32], targets: NDArray[np.int64], wi: NDArray[np.float64], wu: NDArray[np.float64]) -> None:
        if logits.shape[0] == 0:
            return
        self.w_mass += float(np.sum(wi))
        self.u_mass += float(np.sum(wu))
        for k, bv in enumerate(self.beta_grid):
            _, wg, wh, _, ug, uh = potts_nll_grad_hess_dual_weights_np(logits, targets, wi, wu, float(bv))
            self.w_g[k] += wg
            self.w_h[k] += wh
            self.u_g[k] += ug
            self.u_h[k] += uh
        wn1, _, _, un1, _, _ = potts_nll_grad_hess_dual_weights_np(logits, targets, wi, wu, 1.0)
        self.w_nll_t1 += wn1
        self.u_nll_t1 += un1
        ece_accum_np(logits, targets, wi, 1.0, *self.w_ece)
        ece_accum_np(logits, targets, wu, 1.0, *self.u_ece)


@dataclass(slots=True)
class HmmGridStream:
    beta_grid: NDArray[np.float64]
    g: NDArray[np.float64]
    h: NDArray[np.float64]
    w_mass: float = 0.0
    n_obs: int = 0

    @classmethod
    def create(cls, beta_grid: NDArray[np.float64]) -> HmmGridStream:
        n = int(beta_grid.shape[0])
        return cls(beta_grid, np.zeros(n), np.zeros(n))

    def update(self, hl: NDArray[np.float32], hq: NDArray[np.float32], hv: NDArray[np.int64], wi: NDArray[np.float64]) -> None:
        if hl.shape[0] == 0:
            return
        wb, ob = 0.0, 0
        for k, bv in enumerate(self.beta_grid):
            _, g, h, w_tot, n_obs = hmm_convex_nll_grad_hess_np(hl, hq, hv, wi, float(bv))
            self.g[k] += g
            self.h[k] += h
            if k == 0:
                wb, ob = w_tot, n_obs
        self.w_mass += wb
        self.n_obs += ob


DEFAULT_STRATIFIED_SEED: Final[int] = 42


def collect_stratified_val_indices(
    shards_dir: Path,
    fo: FoldOverrideMap,
    val_fold: int,
    max_val: int | None,
    *,
    required_aux_flag: int = 0,
    require_homologs: bool = False,
    seed: int = DEFAULT_STRATIFIED_SEED,
) -> tuple[list[tuple[int, int]], NDArray[np.float64], dict[str, Any]]:
    """Deterministic 48-cell Option-A stratified validation sampler with exact Horvitz-Thompson cell scales."""
    m_bytes = (shards_dir / "manifest.json").read_bytes()
    shard_files = [str(s["filename"]) for s in json.loads(m_bytes.decode("utf-8")).get("shards", [])]
    fo.validate_val_fold(val_fold)
    over = fo.validate_corpus_complete(shards_dir, shard_files, manifest_bytes=m_bytes)
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(OPTION_A_NUM_CELLS)]
    with PvvshdCorpus(shards_dir) as corpus:
        for s_i, fn in enumerate(shard_files):
            recs = corpus.shards[s_i].records
            fids = over[fn]
            for r_i, fid in enumerate(fids):
                if int(fid) != int(val_fold):
                    continue
                rec = recs[r_i]
                flags = int(rec["aux_flags"])
                if required_aux_flag != 0 and (flags & required_aux_flag) == 0:
                    continue
                if require_homologs and (int(rec["homolog_count"]) <= 0 or int(rec["homolog_offset"]) == NO_OFFSET):
                    continue
                neff = float(rec["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
                ci = int(option_a_cell_index(int(rec["stratum"]), neff, int(rec["seq_len"])))
                buckets[ci].append((s_i, r_i))

    elig_counts = np.array([len(b) for b in buckets], dtype=np.int64)
    total_elig = int(np.sum(elig_counts))
    ht_scales = np.ones((OPTION_A_NUM_CELLS,), dtype=np.float64)
    if max_val is None or int(max_val) >= total_elig:
        selected = sorted(idx for b in buckets for idx in b)
        sel_counts = elig_counts.copy()
        ht_applied = False
    else:
        budget = max(int(max_val), 1)
        order = [s * 16 + b for b in range(16) for s in range(3)]
        quotas = np.zeros((OPTION_A_NUM_CELLS,), dtype=np.int64)
        rem = budget
        while rem > 0:
            active = [c for c in order if quotas[c] < elig_counts[c]]
            if not active:
                break
            step = max(1, rem // len(active))
            for c in active:
                if rem <= 0:
                    break
                take = min(step, int(elig_counts[c] - quotas[c]), rem)
                quotas[c] += take
                rem -= take
        picked: list[tuple[int, int]] = []
        for c in range(OPTION_A_NUM_CELLS):
            q_c = int(quotas[c])
            if q_c <= 0:
                continue
            pool = buckets[c]
            if q_c >= len(pool):
                picked.extend(pool)
            else:
                perm = np.random.default_rng(int(seed) + c).permutation(len(pool))[:q_c]
                picked.extend(pool[int(j)] for j in perm)
            ht_scales[c] = float(elig_counts[c]) / float(q_c)
        selected = sorted(picked)
        sel_counts = quotas
        ht_applied = True

    stratum_counts = {
        "pdb100": int(np.sum(sel_counts[0:16])),
        "afdb_swissprot": int(np.sum(sel_counts[16:32])),
        "msa_only": int(np.sum(sel_counts[32:48])),
    }
    diag: dict[str, Any] = {
        "sampling_mode": "stratified_48cell_waterfill" if ht_applied else "full_val_fold",
        "sampling_seed": int(seed),
        "max_val_samples": (int(max_val) if max_val is not None else None),
        "total_eligible_val": total_elig,
        "selected_val": len(selected),
        "populated_cells_selected": int(np.sum(sel_counts > 0)),
        "populated_cells_eligible": int(np.sum(elig_counts > 0)),
        "horvitz_thompson_applied": ht_applied,
        "stratum_counts": stratum_counts,
        "cell_eligible_counts": elig_counts.tolist(),
        "cell_selected_counts": sel_counts.tolist(),
        "cell_ht_scales": ht_scales.tolist(),
    }
    return selected, ht_scales, diag


def collapse_homolog_soft_targets_np(
    homolog_aa_u8: NDArray[np.uint8], homolog_valid: NDArray[np.bool_], seq_len: int, homolog_k_sub: int, w_imp_prot: float
) -> tuple[NDArray[np.bool_], NDArray[np.float32], NDArray[np.float64], NDArray[np.float64], int] | None:
    """Exact position-collapsed homolog empirical distribution `(valid_pos, q_targets, w_imp, w_unw, n_hom_sites)`."""
    h_vb = np.asarray(homolog_valid, dtype=np.bool_)
    h_ab = np.asarray(homolog_aa_u8[:, :seq_len], dtype=np.int64)
    slots = [
        (hk, (h_ab[hk] >= 0) & (h_ab[hk] < NUM_AA_CHANNELS))
        for hk in range(min(int(homolog_k_sub), len(h_vb)))
        if bool(h_vb[hk]) and bool(np.any((h_ab[hk] >= 0) & (h_ab[hk] < NUM_AA_CHANNELS)))
    ]
    if not slots:
        return None
    inv_kp = 1.0 / float(len(slots))
    counts = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    for hk, mk in slots:
        pos = np.nonzero(mk)[0]
        np.add.at(counts, (pos, h_ab[hk][pos]), 1.0)
    row_sum = counts.sum(axis=-1)
    valid_pos = row_sum > 0.0
    if not bool(np.any(valid_pos)):
        return None
    cnt_v = row_sum[valid_pos].astype(np.float64)
    return (valid_pos, counts[valid_pos] / row_sum[valid_pos, None], cnt_v * (float(w_imp_prot) * inv_kp), cnt_v * inv_kp, int(row_sum.sum()))
