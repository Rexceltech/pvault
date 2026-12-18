# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strictly unsupervised 48-cell `val_fold` self-consistent 1-T post-MJ fixed-point calibration for `Struct3dTowerV4`."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import brentq  # type: ignore[import-untyped]

from ..constants import PVVEP08_MAX_POTTS_TEMP, STRUCT3D_V4_MODEL_ARCH, AuxPresenceFlags, MsaDepthTier
from ..data.batching import collate_struct3d_batch
from ..data.fold_override import load_fold_override
from ..data.shards import PvvshdCorpus
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT, Struct3dSampleRecord, build_struct3d_v4_sample_numpy
from ..models.layers import potts_conditional_logits_multi
from ..models.struct3d import (
    Struct3dTowerV4,
    compute_struct3d_mj_contact_mask,
    compute_virtual_cb_xyz_torch,
    quarantine_struct3d_query_edges,
)
from ..training.optim import atomic_write_bytes
from .option_a_bins import (
    DEFAULT_MAX_TEMP,
    DEFAULT_MIN_TEMP,
    DEFAULT_STRATIFIED_SEED,
    collapse_homolog_soft_targets_np,
    collect_stratified_val_indices,
    load_option_a_cell_weights,
    option_a_cell_index,
    solve_convex_beta_newton,
)
from .solver import _load_tower_from_checkpoint

S3D_MJ_CALIB_SCHEMA_VERSION: Final[str] = "PVVEP08_S3D_MJ_FIXED_POINT_V1"
S3D_MJ_FIXED_POINT_RESIDUAL_TOL: Final[float] = 1.0e-4
_PRIMARY_BRACKET: Final[tuple[float, float]] = (0.5, 5.0)
_UNCONSTRAINED_MIN_TEMP: Final[float] = 1.0e-3
_UNCONSTRAINED_MAX_TEMP: Final[float] = 1.0e3
_CHUNK_ROWS: Final[int] = 65_536
_LINEARITY_TOL: Final[float] = 1.0e-4


class S3dMjCalibMode(StrEnum):
    """Closed `Struct3dTowerV4` MJ + 1-T calibration parameterization."""

    PRE_TEMP_FIXED = "pre_temp_fixed"
    POST_TEMP_FIXED_POINT = "post_temp_fixed_point"


@dataclass(slots=True)
class ExtractedS3dMjBases:
    """WT-conditioned per-position sufficient statistics for exact post-MJ fixed-point solving."""

    cond_nn: NDArray[np.float32]
    cond_mj_unit: NDArray[np.float32]
    cond_orig: NDArray[np.float32]
    q_targets: NDArray[np.float32]
    w_imp: NDArray[np.float64]
    w_unw: NDArray[np.float64]
    orig_lambda_mj: tuple[float, float]
    batch0_linearity_max_abs_diff: float
    num_proteins: int
    num_positions: int
    num_homolog_sites: int
    sampling_diagnostics: dict[str, Any]


def file_sha256_hex(path: Path) -> str:
    """Computes streaming SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _inv_softplus_f32(val: float) -> float:
    return -80.0 if val <= 0.0 else (math.log(math.expm1(val)) if val < 20.0 else val)


def _soft_nll_grad_hess_linear(
    base_a: NDArray[np.float32], base_b: NDArray[np.float32] | None, scale_b: float,
    q_targets: NDArray[np.float32], w_imp: NDArray[np.float64], beta: float, *, inv_z_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Chunked float64 exact soft-target Potts `(nll, d/dbeta, d2/dbeta2)` on `(base_a + scale_b * base_b) * inv_z_scale`."""
    n_tot, inv_w = int(base_a.shape[0]), 1.0 / max(float(np.sum(w_imp)), 1.0e-15)
    nll_acc = g_acc = h_acc = 0.0
    b_val, sb, iz = float(beta), float(scale_b), float(inv_z_scale)
    for s0 in range(0, n_tot, _CHUNK_ROWS):
        s1 = min(s0 + _CHUNK_ROWS, n_tot)
        z = base_a[s0:s1].astype(np.float64, copy=False)
        if base_b is not None and sb != 0.0:
            z = z + sb * base_b[s0:s1].astype(np.float64, copy=False)
        if iz != 1.0:
            z = z * iz
        bz = z * b_val
        z_max = np.max(bz, axis=-1, keepdims=True)
        exp_s = np.exp(bz - z_max)
        sum_e = np.sum(exp_s, axis=-1, keepdims=True)
        probs = exp_s / sum_e
        q_c, w_c = q_targets[s0:s1].astype(np.float64, copy=False), w_imp[s0:s1]
        qz, ez = np.sum(q_c * z, axis=-1), np.sum(probs * z, axis=-1)
        var = np.maximum(np.sum(probs * (z * z), axis=-1) - ez * ez, 0.0)
        nll_acc += float(np.dot(w_c, z_max[:, 0] + np.log(sum_e[:, 0]) - b_val * qz)) * inv_w
        g_acc += float(np.dot(w_c, ez - qz)) * inv_w
        h_acc += float(np.dot(w_c, var)) * inv_w
    return (nll_acc, g_acc, h_acc)


def _solve_1t_unconstrained(
    base_a: NDArray[np.float32], base_b: NDArray[np.float32] | None, scale_b: float,
    q_targets: NDArray[np.float32], w_imp: NDArray[np.float64], *, inv_z_scale: float = 1.0, init_temp: float = 1.5,
) -> tuple[float, float, bool]:
    """Solves exact unconstrained 1-T optimum `(t_hat, nll_at_t_hat, at_boundary)` over `[1e-3, 1e3]`."""
    beta, at_bnd, _ = solve_convex_beta_newton(
        lambda b: _soft_nll_grad_hess_linear(base_a, base_b, scale_b, q_targets, w_imp, b, inv_z_scale=inv_z_scale),
        min_temp=_UNCONSTRAINED_MIN_TEMP, max_temp=_UNCONSTRAINED_MAX_TEMP, init_beta=1.0 / max(float(init_temp), 1.0e-3),
    )
    nll = _soft_nll_grad_hess_linear(base_a, base_b, scale_b, q_targets, w_imp, beta, inv_z_scale=inv_z_scale)[0]
    return (1.0 / beta, nll, at_bnd)


def _finalize_s3d_mj_solution(
    bases: ExtractedS3dMjBases, *, calib_mode: S3dMjCalibMode, t_star: float, eff_pre_lam: float, lam_post: float,
    t_nn: float, nll_nn: float, nll_orig_t1: float, t_orig: float, nll_orig_ts: float,
) -> dict[str, Any]:
    if not (math.isfinite(t_star) and DEFAULT_MIN_TEMP <= t_star <= DEFAULT_MAX_TEMP):
        raise RuntimeError(f"Solved T*_s3d={t_star!r} outside wire bounds [{DEFAULT_MIN_TEMP}, {DEFAULT_MAX_TEMP}]")
    t_hat_comb, nll_all_hom, comb_bnd = _solve_1t_unconstrained(bases.cond_nn, bases.cond_mj_unit, eff_pre_lam, bases.q_targets, bases.w_imp, init_temp=t_star)
    t_hat_post, _, post_bnd = _solve_1t_unconstrained(bases.cond_nn, bases.cond_mj_unit, eff_pre_lam, bases.q_targets, bases.w_imp, inv_z_scale=1.0 / t_star, init_temp=1.0)
    residual, post_res = float(t_hat_comb - t_star), float(t_hat_post - 1.0)
    if comb_bnd or post_bnd:
        raise RuntimeError(f"Post-solve unconstrained 1-T verification hit boundary: comb_bnd={comb_bnd}, post_bnd={post_bnd}")
    for label, err in (("fixed_point_residual", abs(residual)), ("post_div_residual", abs(post_res))):
        if err >= S3D_MJ_FIXED_POINT_RESIDUAL_TOL:
            raise RuntimeError(f"Post-MJ verification failed on {label}: err={err:.3e} >= {S3D_MJ_FIXED_POINT_RESIDUAL_TOL}")
    return {
        "calib_mode": calib_mode.value, "lambda_mj": float(lam_post), "t_star_s3d": float(t_star),
        "effective_pre_temp_lambda_mj": float(eff_pre_lam), "fixed_point_residual": residual,
        "post_div_residual": post_res, "t_hat_post_div": float(t_hat_post), "nll_all_hom": float(nll_all_hom),
        "nll_nn_only": {"t_star_nn": float(t_nn), "nll_tstar_nn": float(nll_nn)},
        "nll_orig_best_pt": {
            "orig_lambda_mj_h": float(bases.orig_lambda_mj[0]), "orig_lambda_mj_j": float(bases.orig_lambda_mj[1]),
            "nll_t1": float(nll_orig_t1), "t_star_orig": float(t_orig), "nll_tstar_orig": float(nll_orig_ts),
        },
        "batch0_linearity_max_abs_diff": float(bases.batch0_linearity_max_abs_diff),
    }


def solve_s3d_mj_pre_temp_from_bases(bases: ExtractedS3dMjBases, *, lambda_mj_pre: float) -> dict[str, Any]:
    """Solves globally strictly convex 1-T `T*_s3d = argmin_T NLL((E_nn + lambda_mj_pre * E_MJ) / T)` (zero bifurcation)."""
    lam_pre = float(lambda_mj_pre)
    if (not math.isfinite(lam_pre)) or lam_pre < 0.0:
        raise ValueError(f"lambda_mj_pre must be finite >= 0.0, got {lambda_mj_pre!r}")
    t_nn, nll_nn, _ = _solve_1t_unconstrained(bases.cond_nn, None, 0.0, bases.q_targets, bases.w_imp)
    nll_orig_t1 = _soft_nll_grad_hess_linear(bases.cond_orig, None, 0.0, bases.q_targets, bases.w_imp, 1.0)[0]
    t_orig, nll_orig_ts, _ = _solve_1t_unconstrained(bases.cond_orig, None, 0.0, bases.q_targets, bases.w_imp)
    t_star, _, at_bnd = _solve_1t_unconstrained(bases.cond_nn, bases.cond_mj_unit, lam_pre, bases.q_targets, bases.w_imp, init_temp=t_nn)
    if at_bnd or not (DEFAULT_MIN_TEMP <= t_star <= DEFAULT_MAX_TEMP):
        raise RuntimeError(f"Pre-temp lambda_mj_pre={lam_pre} T*={t_star:.6f} out of [{DEFAULT_MIN_TEMP}, {DEFAULT_MAX_TEMP}] (at_boundary={at_bnd})")
    return _finalize_s3d_mj_solution(
        bases, calib_mode=S3dMjCalibMode.PRE_TEMP_FIXED, t_star=t_star, eff_pre_lam=lam_pre,
        lam_post=lam_pre / t_star, t_nn=t_nn, nll_nn=nll_nn, nll_orig_t1=nll_orig_t1, t_orig=t_orig, nll_orig_ts=nll_orig_ts,
    )


def solve_s3d_mj_fixed_point_from_bases(bases: ExtractedS3dMjBases, *, lambda_mj: float) -> dict[str, Any]:
    """Solves exact self-consistent 1-T post-MJ fixed point `T*_s3d` from extracted bases."""
    lam = float(lambda_mj)
    if (not math.isfinite(lam)) or lam < 0.0:
        raise ValueError(f"lambda_mj must be finite >= 0.0, got {lambda_mj!r}")

    t_nn, nll_nn, nn_bnd = _solve_1t_unconstrained(bases.cond_nn, None, 0.0, bases.q_targets, bases.w_imp)
    nll_orig_t1 = _soft_nll_grad_hess_linear(bases.cond_orig, None, 0.0, bases.q_targets, bases.w_imp, 1.0)[0]
    t_orig, nll_orig_ts, _ = _solve_1t_unconstrained(bases.cond_orig, None, 0.0, bases.q_targets, bases.w_imp)

    if lam == 0.0:
        if nn_bnd or not (DEFAULT_MIN_TEMP <= t_nn <= DEFAULT_MAX_TEMP):
            raise RuntimeError(f"Degenerate lambda_mj=0.0 neural T*={t_nn:.6f} out of [{DEFAULT_MIN_TEMP}, {DEFAULT_MAX_TEMP}] (at_boundary={nn_bnd})")
        t_star = float(t_nn)
    else:
        def _g_post(temp: float) -> float:
            # Unclamped d/dbeta NLL(beta * (cond_nn/T + lam*cond_mj))|_{beta=1}: sign-identical to (T_hat_true(T) - T).
            return _soft_nll_grad_hess_linear(
                bases.cond_nn, bases.cond_mj_unit, lam * float(temp), bases.q_targets, bases.w_imp, 1.0, inv_z_scale=1.0 / float(temp)
            )[1]

        lo, hi = _PRIMARY_BRACKET
        g_lo, g_hi = _g_post(lo), _g_post(hi)
        if not (g_lo >= 0.0 >= g_hi):
            grid = np.geomspace(DEFAULT_MIN_TEMP, DEFAULT_MAX_TEMP, 25, dtype=np.float64)
            g_vals = [_g_post(float(t)) for t in grid]
            bracket: tuple[float, float] | None = None
            for i in range(len(grid) - 1):
                if g_vals[i] >= 0.0 >= g_vals[i + 1]:
                    bracket = (float(grid[i]), float(grid[i + 1]))
                    break
            if bracket is None:
                raise RuntimeError(
                    f"No post-MJ 1-T fixed point in [{DEFAULT_MIN_TEMP}, {DEFAULT_MAX_TEMP}] for lambda_mj={lam}: "
                    f"g({DEFAULT_MIN_TEMP})={g_vals[0]:.6e}, min_g={min(g_vals):.6e}, g({DEFAULT_MAX_TEMP})={g_vals[-1]:.6e}"
                )
            lo, hi = bracket
        t_star = float(brentq(_g_post, lo, hi, xtol=1.0e-10, rtol=1.0e-10, maxiter=100))

    return _finalize_s3d_mj_solution(
        bases, calib_mode=S3dMjCalibMode.POST_TEMP_FIXED_POINT, t_star=t_star, eff_pre_lam=lam * t_star,
        lam_post=lam, t_nn=t_nn, nll_nn=nll_nn, nll_orig_t1=nll_orig_t1, t_orig=t_orig, nll_orig_ts=nll_orig_ts,
    )


@torch.no_grad()
def _verify_batch0_mj_linearity(
    model: Struct3dTowerV4, b_dev: dict[str, Any], nbr_q: torch.Tensor, em_q: torch.Tensor,
    wt_s1: torch.Tensor, cond_nn: torch.Tensor, cond_mj_unit: torch.Tensor,
) -> float:
    saved_raw = model.phys_skip_weight_raw.detach().clone()
    try:
        model.phys_skip_weight_raw.data[:2] = _inv_softplus_f32(0.0)
        out0 = model(b_dev)
        assert out0.j_ij is not None
        c0 = potts_conditional_logits_multi(out0.h_i.float(), out0.j_ij.float(), nbr_q, em_q, wt_s1)[:, 0]
        model.phys_skip_weight_raw.data[:2] = _inv_softplus_f32(1.0)
        out1 = model(b_dev)
        assert out1.j_ij is not None
        c1 = potts_conditional_logits_multi(out1.h_i.float(), out1.j_ij.float(), nbr_q, em_q, wt_s1)[:, 0]
    finally:
        model.phys_skip_weight_raw.data.copy_(saved_raw)

    q_mask = b_dev["query_mask"][:, : int(nbr_q.shape[1])].to(torch.bool)
    diff_nn = float(torch.max(torch.abs((cond_nn - c0)[q_mask])).item()) if bool(q_mask.any().item()) else 0.0
    diff_mj = float(torch.max(torch.abs((cond_mj_unit - (c1 - c0))[q_mask])).item()) if bool(q_mask.any().item()) else 0.0
    max_diff = max(diff_nn, diff_mj)
    if max_diff >= _LINEARITY_TOL:
        raise AssertionError(f"Struct3dTowerV4 MJ linearity check failed on batch 0: diff_nn={diff_nn:.3e}, diff_mj={diff_mj:.3e}")
    return max_diff


@torch.no_grad()
def extract_s3d_mj_wtcond_bases(
    *, model: Struct3dTowerV4, device: torch.device, shards_dir: Path, fold_override_path: Path,
    val_fold: int = 1, max_val_samples: int | None = 3000, seed: int = DEFAULT_STRATIFIED_SEED,
    max_tokens: int = 16_384, max_batch_size: int = 32, homolog_k_sub: int = 8,
) -> ExtractedS3dMjBases:
    """Single-pass MPNN extraction of `(cond_nn, cond_mj_unit, cond_orig)` on 48-cell stratified `val_fold` `ALL_HOM`."""
    fo = load_fold_override(fold_override_path, expected_num_folds=None)
    cell_weights, _ = load_option_a_cell_weights(fold_override_path)
    val_indices, ht_scales, samp_diag = collect_stratified_val_indices(
        shards_dir, fo, val_fold, max_val_samples,
        required_aux_flag=int(AuxPresenceFlags.HAS_3D_COORDS), require_homologs=True, seed=seed,
    )
    eff_w = cell_weights * ht_scales
    model.eval()
    lam_t = model.effective_phys_skip_weights().detach().cpu().numpy()
    lam_orig = (float(lam_t[0]), float(lam_t[1]))

    batch0_diff: float | None = None
    n_prot = n_hom_sites = 0
    raw_chunks: list[tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]]] = []

    with PvvshdCorpus(shards_dir) as corpus:
        offsets = [0]
        for sh in corpus.shards[:-1]:
            offsets.append(offsets[-1] + len(sh))
        b_smps: list[Struct3dSampleRecord] = []
        b_wi: list[float] = []
        cur_max = 0

        def _flush() -> None:
            nonlocal n_prot, n_hom_sites, batch0_diff
            if not b_smps:
                return
            b_dev: dict[str, Any] = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in collate_struct3d_batch(b_smps).items()
            }
            out = model(b_dev)
            assert out.j_ij is not None
            k_q = int(out.j_ij.shape[2])
            nbr_q, em_q, rev_q = quarantine_struct3d_query_edges(
                b_dev["nbr_idx"], b_dev["edge_mask"], b_dev["rev_edge_slot"], b_dev["same_chain"], b_dev["query_lengths"], k_q
            )
            wt_s1 = b_dev["aa_u8"][:, : int(nbr_q.shape[1])].long().unsqueeze(1)
            cond_orig_t = potts_conditional_logits_multi(out.h_i.float(), out.j_ij.float(), nbr_q, em_q, wt_s1)[:, 0]
            a_ij, q_f = compute_struct3d_mj_contact_mask(b_dev, compute_virtual_cb_xyz_torch(b_dev["coord_n_ca_c_o"], b_dev["coord_mask"]), nbr_q, em_q, rev_q, k_q)
            cond_mj_1 = (a_ij.sum(dim=-1).unsqueeze(-1) * model._mj_1body_r_minus_mu) * q_f
            cond_mj_2 = potts_conditional_logits_multi(
                torch.zeros_like(cond_mj_1), a_ij.unsqueeze(-1).unsqueeze(-1) * model._mj_2body_j_dc, nbr_q, em_q, wt_s1
            )[:, 0]
            cond_mj_u = cond_mj_1 + cond_mj_2
            cond_nn_t = cond_orig_t - lam_orig[0] * cond_mj_1 - lam_orig[1] * cond_mj_2
            if batch0_diff is None:
                batch0_diff = _verify_batch0_mj_linearity(model, b_dev, nbr_q, em_q, wt_s1, cond_nn_t, cond_mj_u)

            nn_np, mj_np, orig_np = cond_nn_t.cpu().numpy(), cond_mj_u.cpu().numpy(), cond_orig_t.cpu().numpy()
            for b_i, smp in enumerate(b_smps):
                lq = int(smp.query_len)
                col = collapse_homolog_soft_targets_np(smp.homolog_aa_u8, smp.homolog_valid, lq, homolog_k_sub, b_wi[b_i])
                if col is None:
                    continue
                valid_pos, q_v, wi_v, wu_v, n_hs = col
                n_prot += 1
                n_hom_sites += n_hs
                raw_chunks.append((nn_np[b_i, :lq][valid_pos], mj_np[b_i, :lq][valid_pos], orig_np[b_i, :lq][valid_pos], q_v, wi_v, wu_v))
            b_smps.clear()
            b_wi.clear()

        for s_i, r_i in sorted(val_indices, key=lambda sr: (int(corpus.shards[sr[0]].records[sr[1]]["seq_len"]), sr[0], sr[1])):
            view = corpus[offsets[s_i] + r_i]
            ci = int(option_a_cell_index(int(view.record["stratum"]), float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)]), int(view.record["seq_len"])))
            smp = build_struct3d_v4_sample_numpy(
                view, is_training=False, k_neighbors=model.cfg.k_neighbors, partner_k_neighbors=model.cfg.partner_k_neighbors,
                max_partner_nodes=model.cfg.max_partner_nodes, dropout_cfg=DEFAULT_MODALITY_DROPOUT, partner_dropout_prob=0.0, pocket_dropout_prob=0.0,
            )
            eff_l = int(smp.query_len) + int(smp.partner_len)
            if b_smps and (len(b_smps) >= max_batch_size or (len(b_smps) + 1) * max(cur_max, eff_l) > max_tokens):
                _flush()
                cur_max = 0
            b_smps.append(smp)
            b_wi.append(float(eff_w[ci]))
            cur_max = max(cur_max, eff_l)
        _flush()

    if not raw_chunks or batch0_diff is None:
        raise RuntimeError(f"Zero valid Struct3dTowerV4 WT-conditioned ALL_HOM sites in val_fold={val_fold}")
    nn_cat = np.concatenate([c[0] for c in raw_chunks], axis=0)
    return ExtractedS3dMjBases(
        cond_nn=nn_cat, cond_mj_unit=np.concatenate([c[1] for c in raw_chunks], axis=0),
        cond_orig=np.concatenate([c[2] for c in raw_chunks], axis=0), q_targets=np.concatenate([c[3] for c in raw_chunks], axis=0),
        w_imp=np.concatenate([c[4] for c in raw_chunks], axis=0), w_unw=np.concatenate([c[5] for c in raw_chunks], axis=0),
        orig_lambda_mj=lam_orig, batch0_linearity_max_abs_diff=batch0_diff, num_proteins=n_prot,
        num_positions=int(nn_cat.shape[0]), num_homolog_sites=n_hom_sites, sampling_diagnostics=samp_diag,
    )


def solve_s3d_mj_fixed_point(
    *, checkpoint_path: str | Path, shards_dir: str | Path, fold_override_path: str | Path,
    lambda_mj: float | None = None, lambda_mj_pre: float | None = None,
    val_fold: int = 1, max_val_samples: int | None = 3000, seed: int = DEFAULT_STRATIFIED_SEED, use_raw_weights: bool = False,
    device_str: str = "auto", max_tokens: int = 16_384, max_batch_size: int = 32, homolog_k_sub: int = 8,
) -> dict[str, Any]:
    """Solves 1-T post-MJ calibration (`pre_temp_fixed` via `lambda_mj_pre` or `post_temp_fixed_point` via `lambda_mj`)."""
    if lambda_mj is not None and lambda_mj_pre is not None:
        raise ValueError("Cannot pass both lambda_mj and lambda_mj_pre (mutually exclusive)")
    t0 = time.perf_counter()
    cp, sd_p, fo_p = Path(checkpoint_path), Path(shards_dir), Path(fold_override_path)
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    model, arch, meta = _load_tower_from_checkpoint(cp, use_raw_weights=use_raw_weights, device=device)
    if arch != STRUCT3D_V4_MODEL_ARCH or not isinstance(model, Struct3dTowerV4):
        raise ValueError(f"s3d_mj_calib requires Struct3dTowerV4 checkpoint, got {arch!r}")
    bases = extract_s3d_mj_wtcond_bases(
        model=model, device=device, shards_dir=sd_p, fold_override_path=fo_p, val_fold=val_fold,
        max_val_samples=max_val_samples, seed=seed, max_tokens=max_tokens, max_batch_size=max_batch_size, homolog_k_sub=homolog_k_sub,
    )
    sol = (
        solve_s3d_mj_pre_temp_from_bases(bases, lambda_mj_pre=float(lambda_mj_pre))
        if lambda_mj_pre is not None
        else solve_s3d_mj_fixed_point_from_bases(bases, lambda_mj=(0.10 if lambda_mj is None else float(lambda_mj)))
    )
    return {
        "schema_version": S3D_MJ_CALIB_SCHEMA_VERSION, "checkpoint_path": str(cp), "checkpoint_sha256": file_sha256_hex(cp),
        "weights_source": meta["weights_source"], "epoch": meta["epoch"], "fold_override_path": str(fo_p),
        "val_fold": int(val_fold), "seed": int(seed), "max_val_samples": max_val_samples,
        "num_proteins": bases.num_proteins, "num_positions": bases.num_positions, "num_homolog_sites": bases.num_homolog_sites,
        **sol, "sampling_diagnostics": bases.sampling_diagnostics, "elapsed_secs": round(time.perf_counter() - t0, 3),
    }


def load_and_validate_s3d_calib_json(
    calib_json_path: str | Path, *, checkpoint_paths: list[Path], use_raw_weights: bool
) -> tuple[dict[str, Any], float, float, float]:
    """Fail-closed loader for `PVVEP08_S3D_MJ_FIXED_POINT_V1` returning `(receipt, t_star_s3d, lambda_mj, effective_pre_temp_lambda_mj)`."""
    if len(checkpoint_paths) != 1:
        raise ValueError(f"--s3d-calib-json requires exactly 1 struct3d checkpoint, got {len(checkpoint_paths)}")
    cp = checkpoint_paths[0]
    rec: dict[str, Any] = json.loads(Path(calib_json_path).read_text(encoding="utf-8"))
    if str(rec.get("schema_version", "")) != S3D_MJ_CALIB_SCHEMA_VERSION:
        raise ValueError(f"Unsupported s3d calib schema_version: {rec.get('schema_version')!r}")
    _ = S3dMjCalibMode(str(rec.get("calib_mode", S3dMjCalibMode.POST_TEMP_FIXED_POINT.value)))
    t_star, lam_mj = float(rec.get("t_star_s3d", float("nan"))), float(rec.get("lambda_mj", float("nan")))
    eff_pre, residual, t_post = float(rec.get("effective_pre_temp_lambda_mj", float("nan"))), float(rec.get("fixed_point_residual", float("nan"))), float(rec.get("t_hat_post_div", float("nan")))
    if not (math.isfinite(t_star) and 0.0 < t_star <= float(PVVEP08_MAX_POTTS_TEMP)):
        raise ValueError(f"Invalid s3d calib t_star_s3d={t_star!r}")
    if (not math.isfinite(lam_mj)) or lam_mj < 0.0 or (not math.isfinite(eff_pre)) or eff_pre < 0.0:
        raise ValueError(f"Invalid s3d calib MJ weights: lambda_mj={lam_mj!r}, effective_pre_temp_lambda_mj={eff_pre!r}")
    for name, err, val in (
        ("effective_pre_temp_lambda_mj", abs(eff_pre - lam_mj * t_star), eff_pre),
        ("fixed_point_residual", abs(residual), residual),
        ("t_hat_post_div", abs(t_post - 1.0), t_post),
    ):
        if (not math.isfinite(val)) or err > S3D_MJ_FIXED_POINT_RESIDUAL_TOL:
            raise ValueError(f"s3d calib {name}={val!r} failed tolerance {S3D_MJ_FIXED_POINT_RESIDUAL_TOL}")
    rec_sha, actual_sha = str(rec.get("checkpoint_sha256", "")).strip().lower(), file_sha256_hex(cp)
    if not rec_sha or rec_sha != actual_sha:
        raise ValueError(f"s3d calib checkpoint_sha256 mismatch: receipt={rec_sha!r} vs checkpoint {cp.name}={actual_sha!r}")
    ckpt_payload: dict[str, Any] = torch.load(cp, map_location="cpu", weights_only=False)
    actual_ws = "raw" if (use_raw_weights or not isinstance(ckpt_payload.get("ema_state_dict"), dict)) else "ema"
    if str(rec.get("weights_source", "")) != actual_ws:
        raise ValueError(f"s3d calib weights_source mismatch: receipt={rec.get('weights_source')!r} vs export={actual_ws!r}")
    return rec, t_star, lam_mj, eff_pre


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="1-T post-MJ calibration for Struct3dTowerV4 (--lambda-mj-pre or --lambda-mj)")
    for req_flag in ("--checkpoint", "--shards-dir", "--fold-override", "--out-json"):
        ap.add_argument(req_flag, required=True)
    for int_flag, default_v in (("--val-fold", 1), ("--max-val-samples", 3000), ("--seed", DEFAULT_STRATIFIED_SEED), ("--max-tokens", 16_384), ("--max-batch-size", 32), ("--homolog-k-sub", 8)):
        ap.add_argument(int_flag, type=int, default=default_v)
    ap.add_argument("--lambda-mj", type=float, default=None)
    ap.add_argument("--lambda-mj-pre", type=float, default=None)
    ap.add_argument("--use-raw-weights", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = ap.parse_args(argv)
    rec = solve_s3d_mj_fixed_point(
        checkpoint_path=args.checkpoint, shards_dir=args.shards_dir, fold_override_path=args.fold_override,
        lambda_mj=args.lambda_mj, lambda_mj_pre=args.lambda_mj_pre, val_fold=int(args.val_fold),
        max_val_samples=args.max_val_samples, seed=int(args.seed), use_raw_weights=bool(args.use_raw_weights),
        device_str=str(args.device), max_tokens=int(args.max_tokens), max_batch_size=int(args.max_batch_size),
        homolog_k_sub=int(args.homolog_k_sub),
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out_p, (json.dumps(rec, indent=2) + "\n").encode("utf-8"))
    sd = rec["sampling_diagnostics"]
    print(json.dumps({**{k: v for k, v in rec.items() if k != "sampling_diagnostics"}, "stratum_counts": sd["stratum_counts"], "populated_cells_selected": sd["populated_cells_selected"]}, indent=2))


if __name__ == "__main__":
    main()
