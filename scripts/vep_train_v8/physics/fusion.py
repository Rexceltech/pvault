# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` 2-pass 0-parameter analytical Convex LoP fusion (`D3-eq` & `D4-div-k1`)
and exact 6-site `sqrt(w_i w_j)` Hamiltonian primitives.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from ..constants import (
    NUM_AA_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    PVVEP08_DEFAULT_POTTS_TEMP,
    PVVEP08_DEFAULT_RMS_EPS,
    PVVEP08_DEFAULT_RMS_MIN_SCALE,
    PVVEP08_DIV_SHELL_WEIGHTS,
    PVVEP08_V81_NEFF_RAMP_K,
    FusionMode,
    StructureModality,
)

_LN_20_F64: Final[float] = math.log(float(NUM_AA_CHANNELS))


@dataclass(frozen=True, slots=True)
class Struct3dInferOutput:
    """Typed pure-NumPy `Struct3dTowerV4` inference output."""

    h_i: npt.NDArray[np.float32]
    j_ij: npt.NDArray[np.float32]
    nbr_idx: npt.NDArray[np.int32]
    edge_mask: npt.NDArray[np.bool_]
    indel_hmm_logits: npt.NDArray[np.float32]
    ins_aa_logits: npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class EvoInferOutput:
    """Typed pure-NumPy `EvoTowerV6` inference output."""

    h_i: npt.NDArray[np.float32]
    j_ij: npt.NDArray[np.float32]
    nbr_idx: npt.NDArray[np.int32]
    edge_mask: npt.NDArray[np.bool_]
    hopfield_w: npt.NDArray[np.float32] | None
    hopfield_gamma_eff: npt.NDArray[np.float32] | None
    indel_hmm_logits: npt.NDArray[np.float32]
    ins_aa_logits: npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class FusedTowerOutput:
    """Typed output of 2-pass 0-parameter analytical Convex LoP fusion."""

    seq_len: int
    fusion_mode: FusionMode
    c_3d: npt.NDArray[np.float32]
    m_evo: npt.NDArray[np.float32]
    alpha_3d: npt.NDArray[np.float32]
    beta_evo: npt.NDArray[np.float32]
    s3d_potts_temp: float
    evo_potts_temp: float
    s3d_cond_raw: npt.NDArray[np.float32] | None
    evo_cond_raw: npt.NDArray[np.float32] | None
    s3d_cond_w: npt.NDArray[np.float64] | None
    evo_cond_w: npt.NDArray[np.float64] | None
    cond_fused_nats: npt.NDArray[np.float64]
    fused_single_de_nats: npt.NDArray[np.float64]
    sigma_fused_nats: float


def sanitize_potts_temp(raw: float | None) -> float:
    return v if (raw is not None and math.isfinite(v := float(raw)) and v > 0.0) else 1.0


def sanitize_sqrt_site_weights_f64(
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64], seq_len: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    sw_raw = np.asarray(site_weights, dtype=np.float64)
    w = np.where(np.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, 0.0)
    if len(w) != seq_len:
        out = np.zeros((seq_len,), dtype=np.float64)
        n = min(len(w), seq_len)
        out[:n] = w[:n]
        w = out
    return w, np.sqrt(w)


def compute_tower_cond_and_single_de_numpy(
    h_i: npt.NDArray[np.float32],
    j_ij: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    wt: npt.NDArray[np.int64],
    *,
    hopfield_w: npt.NDArray[np.float32] | None = None,
    hopfield_gamma_eff: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Unweighted Pass-1 conditional logits `[L, 20]` and single-mutant delta-E `[L, 20]`."""
    seq_len = int(h_i.shape[0])
    cond = np.asarray(h_i, dtype=np.float64).copy()
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)
    for i in range(seq_len):
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if 0 <= j < seq_len:
                wj = int(wt[j])
                if 0 <= wj < NUM_AA_CHANNELS:
                    cond[i] += j64[i, s, :, wj]
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        valid = (wt >= 0) & (wt < NUM_AA_CHANNELS)
        safe_wt = np.where(valid, wt, 0)
        w_wt = w64[np.arange(seq_len), safe_wt, :] * valid[:, None].astype(np.float64)
        s_tot = w_wt.sum(axis=0)
        for i in range(seq_len):
            cond[i] += w64[i] @ (g64 * (s_tot - w_wt[i]))
    cond32 = cond.astype(np.float32)
    valid_wt = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    safe_wt = np.where(valid_wt, wt, 0)
    wt_val = cond32[np.arange(seq_len), safe_wt][:, None]
    de_mat = np.where(valid_wt[:, None], cond32 - wt_val, np.float32(0.0)).astype(np.float32)
    return cond32, de_mat


def compute_tower_cond_w_numpy(
    h_i: npt.NDArray[np.float32],
    j_ij: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    wt_aa: npt.NDArray[np.int64],
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    *,
    hopfield_w: npt.NDArray[np.float32] | None = None,
    hopfield_gamma_eff: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float64]:
    """Site 1 of exact `sqrt(w_i w_j)` Hamiltonian: Pass-2 weighted conditional logits `[L, 20]` fp64."""
    h64 = np.asarray(h_i, dtype=np.float64)
    seq_len = int(h64.shape[0])
    cond = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    if seq_len == 0:
        return cond

    w, sw = sanitize_sqrt_site_weights_f64(site_weights, seq_len)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)
    k_width = int(nbr.shape[1]) if nbr.ndim == 2 else 0

    for i in range(seq_len):
        wi = float(w[i])
        swi = float(sw[i])
        if wi == 0.0:
            continue
        cond[i] = wi * h64[i]
        for s in range(k_width):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if j < 0 or j >= seq_len:
                continue
            swj = float(sw[j])
            if swj == 0.0:
                continue
            wj = int(wt[j])
            if 0 <= wj < NUM_AA_CHANNELS:
                cond[i] += (swi * swj) * j64[i, s, :, wj]

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        valid = (wt >= 0) & (wt < NUM_AA_CHANNELS) & (sw > 0.0)
        safe_wt = np.where(valid, wt, 0)
        w_wt = w64[np.arange(seq_len), safe_wt, :] * np.where(valid, sw, 0.0)[:, None]
        s_tot = w_wt.sum(axis=0)
        for i in range(seq_len):
            swi = float(sw[i])
            if swi == 0.0:
                continue
            cond[i] += swi * (w64[i] @ (g64 * (s_tot - w_wt[i])))
    return cond


def eval_sqrtw_mm_epistasis_raw_nats_numpy(
    j_ij: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    wt_aa: npt.NDArray[np.int64],
    muts: Sequence[tuple[int, int]],
    *,
    hopfield_w: npt.NDArray[np.float32] | None = None,
    hopfield_gamma_eff: npt.NDArray[np.float32] | None = None,
) -> float:
    """Sites 2 & 5 of exact `sqrt(w_i w_j)` Hamiltonian: multi-mutant epistasis in raw nats (fp64)."""
    if len(muts) < 2:
        return 0.0
    seq_len = int(j_ij.shape[0])
    w, sw = sanitize_sqrt_site_weights_f64(site_weights, seq_len)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)
    mut_map = dict(muts)

    epi = 0.0
    for p, alt_p in muts:
        swp = float(sw[p])
        if swp == 0.0:
            continue
        wt_p = int(wt[p])
        for s in range(nbr.shape[1]):
            if not em[p, s]:
                continue
            q = int(nbr[p, s])
            if q > p and q in mut_map:
                swq = float(sw[q])
                if swq == 0.0:
                    continue
                alt_q = mut_map[q]
                wt_q = int(wt[q])
                delta_j = (
                    j64[p, s, alt_p, alt_q]
                    - j64[p, s, alt_p, wt_q]
                    - j64[p, s, wt_p, alt_q]
                    + j64[p, s, wt_p, wt_q]
                )
                epi += (swp * swq) * float(delta_j)

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        r = int(g64.shape[0])
        sw_dw_sum = np.zeros((r,), dtype=np.float64)
        w_dw_sq_sum = np.zeros((r,), dtype=np.float64)
        for p, alt_p in muts:
            wp = float(w[p])
            swp = float(sw[p])
            if wp == 0.0:
                continue
            wt_p = int(wt[p])
            dw = w64[p, alt_p] - w64[p, wt_p]
            sw_dw_sum += swp * dw
            w_dw_sq_sum += wp * (dw * dw)
        epi += 0.5 * float(np.sum(g64 * (sw_dw_sum * sw_dw_sum - w_dw_sq_sum)))
    return float(epi)


def eval_sqrtw_subs_and_mm_raw_nats_numpy(
    cond_w: npt.NDArray[np.float64],
    j_ij: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    wt_aa: npt.NDArray[np.int64],
    subs: Sequence[tuple[int, int]],
    *,
    hopfield_w: npt.NDArray[np.float32] | None = None,
    hopfield_gamma_eff: npt.NDArray[np.float32] | None = None,
) -> float:
    """Sites 4 & 5 of exact `sqrt(w_i w_j)` Hamiltonian: 1-body + 2-body substitution energy."""
    if not subs:
        return 0.0
    wt = np.asarray(wt_aa, dtype=np.int64)
    total = 0.0
    for p, alt in subs:
        wp = int(wt[p])
        if 0 <= wp < NUM_AA_CHANNELS and 0 <= alt < NUM_AA_CHANNELS and wp != alt:
            total += float(cond_w[p, alt] - cond_w[p, wp])
    total += eval_sqrtw_mm_epistasis_raw_nats_numpy(
        j_ij, nbr_idx, edge_mask, site_weights, wt_aa, subs,
        hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
    )
    return float(total)


def eval_sqrtw_md_coupling_raw_nats_numpy(
    j_ij: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    wt_aa: npt.NDArray[np.int64],
    del_s: int,
    del_e: int,
    subs: Sequence[tuple[int, int]],
    *,
    hopfield_w: npt.NDArray[np.float32] | None = None,
    hopfield_gamma_eff: npt.NDArray[np.float32] | None = None,
) -> float:
    """Site 6 of exact `sqrt(w_i w_j)` Hamiltonian: `M x D` coupling in raw nats (fp64)."""
    if del_s >= del_e or not subs:
        return 0.0
    seq_len = int(j_ij.shape[0])
    w, sw = sanitize_sqrt_site_weights_f64(site_weights, seq_len)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)

    md = 0.0
    for q, alt_q in subs:
        swq = float(sw[q])
        if swq == 0.0:
            continue
        wt_q = int(wt[q])
        if wt_q < 0 or wt_q >= NUM_AA_CHANNELS or alt_q < 0 or alt_q >= NUM_AA_CHANNELS or alt_q == wt_q:
            continue
        for s in range(nbr.shape[1]):
            if not em[q, s]:
                continue
            j = int(nbr[q, s])
            if del_s <= j < del_e:
                swj = float(sw[j])
                if swj == 0.0:
                    continue
                wt_j = int(wt[j])
                if 0 <= wt_j < NUM_AA_CHANNELS:
                    md += (swq * swj) * float(j64[q, s, alt_q, wt_j] - j64[q, s, wt_q, wt_j])

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        r = int(g64.shape[0])
        sw_m_sum = np.zeros((r,), dtype=np.float64)
        for q, alt_q in subs:
            swq = float(sw[q])
            if swq == 0.0:
                continue
            wt_q = int(wt[q])
            if 0 <= wt_q < NUM_AA_CHANNELS and 0 <= alt_q < NUM_AA_CHANNELS and alt_q != wt_q:
                sw_m_sum += swq * (w64[q, alt_q] - w64[q, wt_q])
        wt_d = wt[del_s:del_e]
        valid_d = (wt_d >= 0) & (wt_d < NUM_AA_CHANNELS) & (w[del_s:del_e] > 0.0)
        safe_d = np.where(valid_d, wt_d, 0)
        d_slice = w64[np.arange(del_s, del_e), safe_d, :] * np.where(valid_d, sw[del_s:del_e], 0.0)[:, None]
        md += float(np.sum(g64 * sw_m_sum * d_slice.sum(axis=0)))
    return float(md)


def compute_shannon_info_gain_site_numpy(cond_row: npt.NDArray[np.float32] | npt.NDArray[np.float64], temp: float) -> float:
    """Exact fp64 Shannon information gain `I = max(0, ln(20) - H(softmax(cond / T)))`."""
    row = np.asarray(cond_row, dtype=np.float64)
    if not bool(np.all(np.isfinite(row))):
        return 0.0
    scaled = row / sanitize_potts_temp(temp)
    ex = np.exp(scaled - float(np.max(scaled)))
    z = float(np.sum(ex))
    if not (math.isfinite(z) and z > 0.0):
        return 0.0
    p = ex / z
    ent = -float(np.sum(np.where(p > 0.0, p * np.log(np.maximum(p, 1.0e-300)), 0.0)))
    return max(0.0, _LN_20_F64 - ent)


def compute_n_eff_div_numpy(shell_log1p_neff: npt.NDArray[np.float32] | Sequence[float]) -> float:
    """Divergence-weighted `N_eff_div = sum_s d_s * expm1(clamp(shell_log1p_neff[s], 0, 12))`."""
    n_eff_div = 0.0
    for s, d_s in enumerate(PVVEP08_DIV_SHELL_WEIGHTS):
        raw = float(shell_log1p_neff[s]) if s < len(shell_log1p_neff) else 0.0
        clamped = min(max(raw, 0.0), 12.0) if math.isfinite(raw) else (12.0 if raw > 0.0 else 0.0)
        n_eff_div += d_s * math.expm1(clamped)
    return n_eff_div if (math.isfinite(n_eff_div) and n_eff_div > 0.0) else 0.0


def compute_d4_div_k1_laplace_factor_numpy(shell_log1p_neff: npt.NDArray[np.float32] | Sequence[float]) -> float:
    """Canonical Laplace `k = 1` molecular-clock coverage `N_eff_div / (N_eff_div + 1)`."""
    n_eff_div = compute_n_eff_div_numpy(shell_log1p_neff)
    return n_eff_div / (n_eff_div + 1.0) if n_eff_div > 0.0 else 0.0


def _resolve_v81_s3d_site_state_numpy(
    seq_len: int, *, coord_valid: npt.NDArray[np.bool_] | None,
    structure_modality: StructureModality | int | None, plddt: npt.NDArray[np.float32] | None,
) -> tuple[npt.NDArray[np.float32], list[float | None]]:
    if coord_valid is None or structure_modality is None:
        raise ValueError("fusion_mode in {2, 3} with s3d_out requires explicit coord_valid and structure_modality")
    mod, cv = StructureModality(int(structure_modality)), np.asarray(coord_valid, dtype=np.bool_)
    c3 = np.zeros((seq_len,), dtype=np.float32)
    orphan_plddt: list[float | None] = [None] * seq_len
    if mod is StructureModality.NONE:
        return c3, orphan_plddt
    if mod is StructureModality.EXPERIMENTAL or plddt is None:
        return np.where(cv[:seq_len], np.float32(1.0), np.float32(0.0)).astype(np.float32), orphan_plddt
    p_arr = np.asarray(plddt, dtype=np.float32)
    for i in range(seq_len):
        if not bool(cv[i]):
            continue
        raw_p = float(p_arr[i])
        p_clean = float(np.float32(min(max(raw_p, 0.0), 100.0) if math.isfinite(raw_p) else (100.0 if raw_p > 0.0 else 0.0)))
        c3[i] = np.float32(min(max((np.float32(p_clean) - np.float32(40.0)) / np.float32(30.0), np.float32(0.0)), np.float32(1.0)))
        orphan_plddt[i] = p_clean
    return c3, orphan_plddt


def _resolve_v82_site_conservation_numpy(
    seq_len: int, *, has_msa_col: npt.NDArray[np.bool_] | None, tier_scalars: npt.NDArray[np.float32] | None,
) -> npt.NDArray[np.float32]:
    """Fail-closed per-site `cons_i in [0, 1]` from `tier_scalars [L, 4]` with `gap_frac < 1.0` guard."""
    if tier_scalars is None:
        raise ValueError("fusion_mode=3 (v82_poe) with evo_out requires explicit tier_scalars of shape (L, 4)")
    ts = np.asarray(tier_scalars, dtype=np.float32)
    if ts.ndim != 2 or ts.shape != (seq_len, 4):
        raise ValueError(f"fusion_mode=3 (v82_poe) requires tier_scalars with shape ({seq_len}, 4), got {ts.shape}")
    if has_msa_col is None or seq_len == 0:
        return np.zeros((seq_len,), dtype=np.float32)
    hmc = np.zeros((seq_len,), dtype=np.bool_)
    hmc_in = np.asarray(has_msa_col, dtype=np.bool_)
    hmc[: min(len(hmc_in), seq_len)] = hmc_in[: min(len(hmc_in), seq_len)]
    div, gap = ts[:, 1], ts[:, 2]
    ok = hmc & np.isfinite(div) & np.isfinite(gap) & (gap < np.float32(1.0))
    d_clamped = np.clip(np.where(ok, div, np.float32(0.0)), np.float32(0.0), np.float32(1.0))
    return np.where(ok, np.clip(np.float32(1.0) - d_clamped, np.float32(0.0), np.float32(1.0)), np.float32(0.0)).astype(np.float32)


def _compute_v82_poe_weights_numpy(
    c3: npt.NDArray[np.float32], m_evo: npt.NDArray[np.float32], cons: npt.NDArray[np.float32],
    orphan_plddt: list[float | None] | None, w_evo_prior: float,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Exact mirror of Rust `pvvep08_fusion::compute_v82_poe_weights` (`INV-V82-POE-FUSION-1`)."""
    c64 = np.where(np.isfinite(c3), np.clip(c3.astype(np.float64), 0.0, 1.0), 0.0)
    m64 = np.where(np.isfinite(m_evo), np.clip(m_evo.astype(np.float64), 0.0, 1.0), 0.0)
    norm = 1.0 / max(float(np.max(c64 + w_evo_prior * m64)) if len(c3) > 0 else 0.0, 1.0)
    cons64 = np.where(np.isfinite(cons), np.clip(cons.astype(np.float64), 0.0, 1.0), 0.0)
    cons_site = 1.0 - 0.5 * m64 * (1.0 - cons64)
    c_eff = c64.copy()
    if orphan_plddt is not None:
        for i, p_orph in enumerate(orphan_plddt):
            if m64[i] == 0.0 and p_orph is not None:
                c_eff[i] = max(float(c64[i]), 0.05 * min(max(p_orph / 40.0, 0.1), 1.0))
    return (norm * cons_site * c_eff).astype(np.float32), (norm * cons_site * w_evo_prior * m64).astype(np.float32)


def compute_convex_lop_weights_site_numpy(c_3d: float, m_evo: float, info_3d: float, info_evo: float) -> tuple[float, float]:
    """Exact mirror of Rust `pvvep08_fusion::compute_convex_lop_weights_site`."""
    c = min(max(float(c_3d), 0.0), 1.0) if math.isfinite(float(c_3d)) else 0.0
    m = min(max(float(m_evo), 0.0), 1.0) if math.isfinite(float(m_evo)) else 0.0
    cap = max(c, m)
    if cap <= 0.0:
        return 0.0, 0.0
    i3 = max(float(info_3d), 0.0) if math.isfinite(float(info_3d)) else 0.0
    ie = max(float(info_evo), 0.0) if math.isfinite(float(info_evo)) else 0.0
    u3, ue = c * i3, m * ie
    if (denom := u3 + ue) > 0.0:
        return float(np.float32(cap * (u3 / denom))), float(np.float32(cap * (ue / denom)))
    if (cm_sum := c + m) > 0.0:
        return float(np.float32(cap * (c / cm_sum))), float(np.float32(cap * (m / cm_sum)))
    return 0.0, 0.0


def fuse_pvvep08_towers_numpy(
    *,
    s3d_out: Struct3dInferOutput | None,
    evo_out: EvoInferOutput | None,
    wt_aa: npt.NDArray[np.int64],
    c_3d: npt.NDArray[np.float32],
    has_msa_col: npt.NDArray[np.bool_] | None,
    tier_neff: float,
    shell_log1p_neff: npt.NDArray[np.float32] | Sequence[float] | None = None,
    fusion_mode: FusionMode = FusionMode.EQUAL_CONVEX_LOP,
    s3d_potts_temp: float = PVVEP08_DEFAULT_POTTS_TEMP,
    evo_potts_temp: float = PVVEP08_DEFAULT_POTTS_TEMP,
    rms_eps: float = PVVEP08_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP08_DEFAULT_RMS_MIN_SCALE,
    s3d_info_gain_nats: float = 0.0,
    evo_info_gain_nats: float = 0.0,
    coord_valid: npt.NDArray[np.bool_] | None = None,
    structure_modality: StructureModality | int | None = None,
    plddt: npt.NDArray[np.float32] | None = None,
    tier_scalars: npt.NDArray[np.float32] | None = None,
) -> FusedTowerOutput:
    """Exact 2-pass Convex LoP (`D3-eq`/`D4-div-k1`), `v8.1` reliability, or `v8.2` PoE fusion."""
    wt = np.asarray(wt_aa, dtype=np.int64)
    seq_len = len(wt)
    is_v81 = fusion_mode is FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81
    is_v82 = fusion_mode is FusionMode.ADDITIVE_BAYESIAN_POE_V82
    is_v81_or_v82 = is_v81 or is_v82
    orphan_plddt: list[float | None] | None = None
    if s3d_out is None:
        c3 = np.zeros((seq_len,), dtype=np.float32)
    elif is_v81_or_v82:
        c3, orphan_plddt = _resolve_v81_s3d_site_state_numpy(
            seq_len, coord_valid=coord_valid, structure_modality=structure_modality, plddt=plddt
        )
    else:
        c3 = np.asarray(c_3d, dtype=np.float32)

    v82_cons = (
        _resolve_v82_site_conservation_numpy(seq_len, has_msa_col=has_msa_col, tier_scalars=tier_scalars)
        if (is_v82 and evo_out is not None)
        else np.zeros((seq_len,), dtype=np.float32)
    )

    m_evo = np.zeros((seq_len,), dtype=np.float32)
    if evo_out is not None and has_msa_col is not None:
        hmc = np.asarray(has_msa_col, dtype=np.bool_)
        sh_arr = shell_log1p_neff if shell_log1p_neff is not None else (0.0,) * NUM_PHYLO_SHELLS_V4
        tn_f = float(tier_neff)
        if is_v81_or_v82:
            tn_clean = float(np.float32(tn_f)) if (math.isfinite(tn_f) and tn_f > 0.0) else 0.0
            n_eff_eff = max(tn_clean, compute_n_eff_div_numpy(sh_arr))
            if math.isfinite(n_eff_eff) and n_eff_eff > 0.0:
                m_evo = np.where(hmc, np.float32(n_eff_eff / (n_eff_eff + PVVEP08_V81_NEFF_RAMP_K)), np.float32(0.0)).astype(np.float32)
        elif math.isfinite(tn_f) and tn_f > 0.0:
            pf = np.float32(1.0) if fusion_mode is FusionMode.EQUAL_CONVEX_LOP else np.float32(compute_d4_div_k1_laplace_factor_numpy(sh_arr))
            m_evo = np.where(hmc, pf, np.float32(0.0)).astype(np.float32)

    s3d_cond_raw = compute_tower_cond_and_single_de_numpy(s3d_out.h_i, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, wt)[0] if s3d_out is not None else None
    evo_cond_raw = (
        compute_tower_cond_and_single_de_numpy(
            evo_out.h_i, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, wt,
            hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
        )[0]
        if evo_out is not None else None
    )

    t3, te = sanitize_potts_temp(s3d_potts_temp), sanitize_potts_temp(evo_potts_temp)
    w_evo_prior = (
        float(np.float32(evo_info_gain_nats)) / float(np.float32(s3d_info_gain_nats))
        if (math.isfinite(s3d_info_gain_nats) and math.isfinite(evo_info_gain_nats) and s3d_info_gain_nats > 0.0 and evo_info_gain_nats > 0.0)
        else 1.0
    )
    if is_v82:
        alpha_3d, beta_evo = _compute_v82_poe_weights_numpy(c3, m_evo, v82_cons, orphan_plddt, w_evo_prior)
    else:
        alpha_3d, beta_evo = np.zeros((seq_len,), dtype=np.float32), np.zeros((seq_len,), dtype=np.float32)
        for i in range(seq_len):
            ci, mi = float(c3[i]), float(m_evo[i])
            if is_v81:
                if mi > 0.0:
                    cap, num_evo = max(ci, mi), w_evo_prior * mi
                    denom = ci + num_evo
                    a_i, b_i = float(np.float32(cap * (ci / denom))), float(np.float32(cap * (num_evo / denom)))
                elif orphan_plddt is not None and (p_orph := orphan_plddt[i]) is not None:
                    a_i, b_i = float(np.float32(max(ci, 0.05 * min(max(p_orph / 40.0, 0.1), 1.0)))), 0.0
                else:
                    a_i, b_i = (float(np.float32(ci)), 0.0) if ci > 0.0 else (0.0, 0.0)
            elif fusion_mode is FusionMode.EQUAL_CONVEX_LOP:
                a_i, b_i = compute_convex_lop_weights_site_numpy(ci, mi, 1.0 if ci > 0.0 else 0.0, 1.0 if mi > 0.0 else 0.0)
            else:
                i3 = compute_shannon_info_gain_site_numpy(s3d_cond_raw[i], t3) if (ci > 0.0 and s3d_cond_raw is not None) else 0.0
                ie = compute_shannon_info_gain_site_numpy(evo_cond_raw[i], te) if (mi > 0.0 and evo_cond_raw is not None) else 0.0
                a_i, b_i = compute_convex_lop_weights_site_numpy(ci, mi, i3, ie)
            alpha_3d[i], beta_evo[i] = np.float32(a_i), np.float32(b_i)

    s3d_cond_w = compute_tower_cond_w_numpy(s3d_out.h_i, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, wt, alpha_3d) if s3d_out is not None else None
    evo_cond_w = (
        compute_tower_cond_w_numpy(
            evo_out.h_i, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, wt, beta_evo,
            hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
        )
        if evo_out is not None else None
    )

    cond_fused_nats = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    if s3d_cond_w is not None:
        cond_fused_nats += s3d_cond_w / t3
    if evo_cond_w is not None:
        cond_fused_nats += evo_cond_w / te
    valid_wt = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    safe_wt = np.where(valid_wt, wt, 0)
    fused_single_de_nats = np.where(valid_wt[:, None], cond_fused_nats - cond_fused_nats[np.arange(seq_len), safe_wt][:, None], 0.0)

    cov_w = alpha_3d.astype(np.float64) + beta_evo.astype(np.float64) if is_v81_or_v82 else np.maximum(c3.astype(np.float64), m_evo.astype(np.float64))
    centered = cond_fused_nats - cond_fused_nats.mean(axis=-1, keepdims=True)
    row_var = np.mean(centered * centered, axis=-1)
    w_sum = float(np.sum(np.where(cov_w > 0.0, cov_w, 0.0)))
    floor_rms = max(float(rms_min_scale), 1.0e-3)
    sigma_fused_nats = max(math.sqrt(float(np.sum(np.where(cov_w > 0.0, cov_w * row_var, 0.0))) / w_sum + max(float(rms_eps), 0.0)), floor_rms) if w_sum > 0.0 else floor_rms

    return FusedTowerOutput(
        seq_len=seq_len, fusion_mode=fusion_mode, c_3d=c3, m_evo=m_evo,
        alpha_3d=alpha_3d, beta_evo=beta_evo, s3d_potts_temp=t3, evo_potts_temp=te,
        s3d_cond_raw=s3d_cond_raw, evo_cond_raw=evo_cond_raw, s3d_cond_w=s3d_cond_w,
        evo_cond_w=evo_cond_w, cond_fused_nats=cond_fused_nats,
        fused_single_de_nats=fused_single_de_nats, sigma_fused_nats=sigma_fused_nats,
    )
