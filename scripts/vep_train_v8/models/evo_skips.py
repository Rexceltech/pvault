# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reversible Discrete-Gamma4 CTMC autograd, Yang LUT, and `EvoTowerV6` edge encoders."""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..constants import (
    EVO_V8_OFF_HAS_MSA_COL,
    EVO_V8_OFF_TIER_NEFF,
    NUM_AA_CHANNELS,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    VEP_DEFAULT_MAX_REL_POS,
    compute_yang_gamma4_rates_numpy,
)

_BLOSUM62_20X20: Final[tuple[tuple[int, ...], ...]] = (
    (4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2),
    (0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2),
    (-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3),
    (-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2),
    (-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3),
    (0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3),
    (-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2),
    (-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1),
    (-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2),
    (-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1),
    (-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1),
    (-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2),
    (-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3),
    (-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1),
    (-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2),
    (1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2),
    (0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2),
    (0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1),
    (-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2),
    (-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7),
)

_YANG_MIN_ALPHA: Final[float] = 0.05
_YANG_MAX_ALPHA: Final[float] = 500.0
_YANG_LOG_MIN: Final[float] = math.log(_YANG_MIN_ALPHA)
_YANG_LOG_MAX: Final[float] = math.log(_YANG_MAX_ALPHA)
_YANG_LUT_SIZE: Final[int] = 4096
_YANG_LUT_CACHE: Tensor | None = None


def build_blosum62_ctmc_init() -> tuple[Tensor, Tensor]:
    b62 = np.asarray(_BLOSUM62_20X20, dtype=np.float64)
    s_target = np.exp(b62 * (math.log(2.0) / 2.0))
    triu_r, triu_c = np.triu_indices(NUM_AA_CHANNELS, k=1)
    s_raw = np.log(np.expm1(np.maximum(s_target[triu_r, triu_c], 1.0e-5))).astype(np.float32)
    return torch.zeros((NUM_AA_CHANNELS,), dtype=torch.float32), torch.from_numpy(s_raw)


def build_ctmc_offdiag_buffers() -> tuple[Tensor, Tensor]:
    idx_mat = torch.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=torch.long)
    mask_mat = torch.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=torch.float32)
    triu_r, triu_c = torch.triu_indices(NUM_AA_CHANNELS, NUM_AA_CHANNELS, offset=1)
    for k in range(int(triu_r.numel())):
        r, c = int(triu_r[k]), int(triu_c[k])
        idx_mat[r, c] = idx_mat[c, r] = k
        mask_mat[r, c] = mask_mat[c, r] = 1.0
    return idx_mat.reshape(-1), mask_mat.reshape(-1)


def build_ctmc_pi_and_m(pi_logits: Tensor, s_raw_sym: Tensor, offdiag_idx: Tensor, offdiag_mask: Tensor) -> tuple[Tensor, Tensor]:
    pi = F.softmax(pi_logits.to(torch.float32), dim=-1).clamp_min(1.0e-6)
    pi = pi / pi.sum()
    s_pos = F.softplus(s_raw_sym.to(torch.float32)).clamp_min(1.0e-6)
    s_mat = (s_pos.index_select(0, offdiag_idx) * offdiag_mask).reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS)
    q_diag = -(s_mat * pi.unsqueeze(0)).sum(dim=1)
    rate = (-(pi * q_diag).sum()).clamp_min(1.0e-6)
    sqrt_pi = torch.sqrt(pi)
    m_mat = (sqrt_pi.unsqueeze(1) * s_mat * sqrt_pi.unsqueeze(0)) / rate + torch.diag(q_diag / rate)
    return pi, m_mat


def get_yang_gamma4_lut_cpu() -> Tensor:
    global _YANG_LUT_CACHE
    if _YANG_LUT_CACHE is None:
        grid_u = np.linspace(_YANG_LOG_MIN, _YANG_LOG_MAX, _YANG_LUT_SIZE, dtype=np.float64)
        tbl = np.stack([compute_yang_gamma4_rates_numpy(math.exp(float(u))) for u in grid_u], axis=0).astype(np.float32)
        _YANG_LUT_CACHE = torch.from_numpy(tbl)
    return _YANG_LUT_CACHE.clone()


def compute_yang_gamma4_rates_lut(alpha: Tensor, lut: Tensor) -> Tensor:
    u = torch.log(alpha.to(torch.float32).clamp(_YANG_MIN_ALPHA, _YANG_MAX_ALPHA))
    pos = (u - _YANG_LOG_MIN) * (float(_YANG_LUT_SIZE - 1) / (_YANG_LOG_MAX - _YANG_LOG_MIN))
    idx0 = pos.floor().to(torch.long).clamp(0, _YANG_LUT_SIZE - 2)
    frac = pos - idx0.to(torch.float32)
    r0 = lut.index_select(0, idx0.reshape(1)).squeeze(0)
    r1 = lut.index_select(0, (idx0 + 1).reshape(1)).squeeze(0)
    return (r0 + frac * (r1 - r0)).to(alpha.dtype)


class SymExpmGamma4MatvecFn(torch.autograd.Function):
    """Exact fp64-eigh Discrete-Gamma4 reversible CTMC matvec with exact Fréchet backward."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, mat_m: Tensor, t: Tensor, rates: Tensor) -> Tensor:
        x64 = x.to(torch.float64)
        m64 = 0.5 * (mat_m.to(torch.float64) + mat_m.to(torch.float64).transpose(-1, -2))
        t64, r64 = t.to(torch.float64), rates.to(torch.float64)
        lam, vecs = torch.linalg.eigh(m64)
        lam = lam.clamp_max(0.0)
        x_tilde = x64 @ vecs
        exp_q = torch.exp((t64.unsqueeze(-1) * r64.unsqueeze(0)).unsqueeze(-1) * lam.view(1, 1, NUM_AA_CHANNELS))
        exp_avg = 0.25 * exp_q.sum(dim=1)
        ctx.save_for_backward(vecs, lam, x_tilde, exp_q, exp_avg, t64, r64)
        ctx.dtypes = (x.dtype, mat_m.dtype, t.dtype, rates.dtype)
        out: Tensor = ((x_tilde * exp_avg) @ vecs.transpose(-1, -2)).to(x.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, grad_y: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        vecs, lam, x_tilde, exp_q, exp_avg, t64, r64 = ctx.saved_tensors
        x_dt, m_dt, t_dt, r_dt = ctx.dtypes
        g_tilde = grad_y.to(torch.float64) @ vecs
        grad_x = ((g_tilde * exp_avg) @ vecs.transpose(-1, -2)).to(x_dt) if ctx.needs_input_grad[0] else None
        grad_m: Tensor | None = None
        if ctx.needs_input_grad[1]:
            diff_lam = lam.unsqueeze(1) - lam.unsqueeze(0)
            near_deg = diff_lam.abs() < 1.0e-7
            safe_diff = torch.where(near_deg, torch.ones_like(diff_lam), diff_lam)
            w_acc = torch.zeros_like(diff_lam)
            for q in range(4):
                tq, eq = t64 * r64[q], exp_q[:, q, :]
                w_off = (((x_tilde * eq).transpose(0, 1) @ g_tilde) - (x_tilde.transpose(0, 1) @ (g_tilde * eq))) / safe_diff
                eh = torch.exp(0.5 * tq.unsqueeze(-1) * lam.unsqueeze(0))
                w_deg = (tq.unsqueeze(-1) * x_tilde * eh).transpose(0, 1) @ (g_tilde * eh)
                w_acc = w_acc + 0.25 * torch.where(near_deg, w_deg, w_off)
            grad_m = (vecs @ (0.5 * (w_acc + w_acc.transpose(0, 1))) @ vecs.transpose(0, 1)).to(m_dt)
        grad_t = grad_r = None
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            xg_lam = (x_tilde * g_tilde) * lam.unsqueeze(0)
            if ctx.needs_input_grad[2]:
                grad_t = (0.25 * xg_lam.unsqueeze(1) * r64.view(1, 4, 1) * exp_q).sum(dim=(1, 2)).to(t_dt)
            if ctx.needs_input_grad[3]:
                grad_r = (0.25 * xg_lam.unsqueeze(1) * t64.view(-1, 1, 1) * exp_q).sum(dim=(0, 2)).to(r_dt)
        return grad_x, grad_m, grad_t, grad_r


def apply_sym_expm_gamma4_matvec(x: Tensor, mat_m: Tensor, t: Tensor, rates: Tensor) -> Tensor:
    res: Tensor = SymExpmGamma4MatvecFn.apply(x, mat_m, t, rates)
    return res


def _finish_evo_edge_features(
    rel_pos: Tensor, em: Tensor, rev_edge_slot: Tensor, apc_mi_val: Tensor, gauss_dca_frob: Tensor,
    is_local_seq: Tensor, gauss_dca_edge_stats: Tensor | None, blosum_pca4_edge: Tensor | None,
    *, max_rel_pos: int, use_blosum_pca4: bool,
) -> Tensor:
    device = em.device
    em_f = em.to(torch.float32)
    rel_onehot = F.one_hot(rel_pos, num_classes=2 * int(max_rel_pos) + 1).to(torch.float32) * em_f.unsqueeze(-1)
    z = torch.zeros((), device=device, dtype=torch.float32)
    apc_c = torch.where(em, apc_mi_val.to(torch.float32), z)
    gdca_c = torch.where(em, gauss_dca_frob.to(torch.float32), z)
    scalars = torch.stack([
        apc_c, ((apc_c > 0.0) & em).to(torch.float32), gdca_c, ((gdca_c > 0.0) & em).to(torch.float32),
        torch.where(em, is_local_seq.to(torch.float32), z), ((rev_edge_slot >= 0) & em).to(torch.float32),
    ], dim=-1)
    if gauss_dca_edge_stats is not None:
        st = torch.where(em.unsqueeze(-1), torch.nan_to_num(gauss_dca_edge_stats.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0), z)
    else:
        st = torch.zeros((*em.shape, 4), device=device, dtype=torch.float32)
    parts = [rel_onehot, scalars, st]
    if use_blosum_pca4:
        if blosum_pca4_edge is not None:
            pca = torch.where(em.unsqueeze(-1), torch.nan_to_num(blosum_pca4_edge.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0), z)
        else:
            pca = torch.zeros((*em.shape, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), device=device, dtype=torch.float32)
        parts.append(pca)
    return torch.cat(parts, dim=-1)


def compute_evo_v6_edge_features_torch(
    nbr_idx: Tensor, edge_mask: Tensor, rev_edge_slot: Tensor, apc_mi_val: Tensor,
    gauss_dca_frob: Tensor, is_local_seq: Tensor, gauss_dca_edge_stats: Tensor | None = None,
    blosum_pca4_edge: Tensor | None = None, *, max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS, use_blosum_pca4: bool = False,
) -> Tensor:
    with torch.amp.autocast(device_type=nbr_idx.device.type, enabled=False):
        seq_len, em = nbr_idx.shape[1], edge_mask.to(torch.bool)
        safe_j = torch.where(em, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long)).clamp(0, max(seq_len - 1, 0))
        pos_i = torch.arange(seq_len, device=nbr_idx.device, dtype=torch.long)[None, :, None]
        rel_pos = (safe_j - pos_i).clamp(-max_rel_pos, max_rel_pos) + max_rel_pos
        return _finish_evo_edge_features(
            rel_pos, em, rev_edge_slot, apc_mi_val, gauss_dca_frob, is_local_seq,
            gauss_dca_edge_stats, blosum_pca4_edge, max_rel_pos=max_rel_pos, use_blosum_pca4=use_blosum_pca4,
        )


def compute_evo_v6_edge_features_packed_torch(
    local_pos: Tensor, nbr_local_idx: Tensor, edge_mask: Tensor, rev_edge_slot: Tensor, apc_mi_val: Tensor,
    gauss_dca_frob: Tensor, is_local_seq: Tensor, gauss_dca_edge_stats: Tensor | None = None,
    blosum_pca4_edge: Tensor | None = None, *, max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS, use_blosum_pca4: bool = False,
) -> Tensor:
    with torch.amp.autocast(device_type=nbr_local_idx.device.type, enabled=False):
        em = edge_mask.to(torch.bool)
        rel_pos = (nbr_local_idx.to(torch.long) - local_pos.to(torch.long).unsqueeze(1)).clamp(-max_rel_pos, max_rel_pos) + max_rel_pos
        rel_pos = torch.where(em, rel_pos, torch.zeros_like(rel_pos))
        return _finish_evo_edge_features(
            rel_pos, em, rev_edge_slot, apc_mi_val, gauss_dca_frob, is_local_seq,
            gauss_dca_edge_stats, blosum_pca4_edge, max_rel_pos=max_rel_pos, use_blosum_pca4=use_blosum_pca4,
        )


def compute_active_tier_neff_padded(node_feat: Tensor, res_mask: Tensor) -> tuple[Tensor, Tensor]:
    with torch.amp.autocast(device_type=node_feat.device.type, enabled=False):
        nf32 = node_feat.to(torch.float32)
        valid = res_mask.to(torch.bool) & (nf32[..., EVO_V8_OFF_HAS_MSA_COL] > 0.5)
        z = torch.zeros_like(nf32[..., EVO_V8_OFF_TIER_NEFF])
        neff_col = torch.where(valid, torch.expm1(6.0 * torch.where(valid, nf32[..., EVO_V8_OFF_TIER_NEFF], z).clamp(0.0, 2.0)), z)
        return neff_col, neff_col.max(dim=1).values


def compute_active_tier_neff_packed(node_feat: Tensor, res_mask: Tensor, batch_id: Tensor, num_proteins: int) -> tuple[Tensor, Tensor]:
    with torch.amp.autocast(device_type=node_feat.device.type, enabled=False):
        nf32 = node_feat.to(torch.float32)
        valid = res_mask.to(torch.bool) & (nf32[:, EVO_V8_OFF_HAS_MSA_COL] > 0.5)
        z = torch.zeros_like(nf32[:, EVO_V8_OFF_TIER_NEFF])
        neff_col = torch.where(valid, torch.expm1(6.0 * torch.where(valid, nf32[:, EVO_V8_OFF_TIER_NEFF], z).clamp(0.0, 2.0)), z)
        buf = torch.zeros((num_proteins + 1,), device=node_feat.device, dtype=torch.float32)
        buf.scatter_reduce_(0, batch_id.to(torch.long), neff_col, reduce="amax", include_self=True)
        return neff_col, buf[:num_proteins]
