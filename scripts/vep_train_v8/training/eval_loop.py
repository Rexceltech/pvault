# SPDX-License-Identifier: AGPL-3.0-or-later
"""Residue-weighted validation, deterministic 25%-masked MSA probe, and checkpoint selection."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ..constants import (
    EVO_V6_MODEL_ARCH,
    NUM_AA_CHANNELS,
    PVVEP08_DEFAULT_RMS_EPS,
    PVVEP08_DEFAULT_RMS_MIN_SCALE,
    STRUCT3D_V4_MODEL_ARCH,
    ResidueAuxBits,
    SelectMetric,
    TowerKind,
)
from ..data.batching import collate_evo_v6_padded, collate_struct3d_batch
from ..data.evo_features import EvoV6SampleRecord
from ..data.fold_override import validate_fold_override_sha256_match
from ..data.sampler import EpochSampleIndex, SampleIndexMeta, TokenBudgetBatchSampler, TowerShardDataset
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT, Struct3dSampleRecord
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.layers import TowerOutput, potts_conditional_logits_multi
from ..models.struct3d import Struct3dV4Config, quarantine_struct3d_query_edges
from .losses import (
    compute_indel_hmm_simplex_loss_stats_torch,
    hopfield_conditional_logits_padded,
    padded_lowrank_and_gdca_cond_logits,
)

MASKED_MSA_PROBE_PROB: Final[float] = 0.25
MASKED_MSA_PROBE_SEED: Final[int] = 20260125
_KL_EPS: Final[float] = 1.0e-12
_WTCOND_TEMP_GRID: Final[tuple[float, ...]] = (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.9, 3.2, 3.6, 4.0)


def default_select_metric_for_tower(tower_kind: TowerKind) -> SelectMetric:
    """Default checkpoint selection metric (`INV-V2-SELECT-METRIC-4`)."""
    if tower_kind is TowerKind.STRUCT3D_V4:
        return SelectMetric.STRUCT3D_WT_NLL
    return SelectMetric.EVO_MASKED_COMPOSITE


def compute_select_metric(val_report: dict[str, Any], metric: SelectMetric) -> float:
    """Computes lower-is-better tower-specific checkpoint selection scalar."""
    if metric is SelectMetric.STRUCT3D_WT_NLL:
        v = val_report.get("val_wt_nll")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("inf")
    if metric is SelectMetric.EVO_POTTS_NLL:
        v = val_report.get("val_homolog_nll")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("inf")
    if metric is SelectMetric.EVO_POTTS_NLL_HOPOFF:
        v = val_report.get("val_homolog_nll_hopoff")
        if v is None:
            v = val_report.get("val_homolog_nll")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("inf")
    if metric is SelectMetric.EVO_MASKED_COMPOSITE:
        h = val_report.get("val_homolog_nll")
        m = val_report.get("val_masked_msa_probe_kl")
        if h is None or m is None:
            return float("inf")
        hf, mf = float(h), float(m)
        if not (math.isfinite(hf) and math.isfinite(mf)):
            return float("inf")
        return hf + 0.5 * mf
    if metric is SelectMetric.EVO_HOPOFF_MASKED_COMPOSITE:
        h = val_report.get("val_homolog_nll_hopoff")
        if h is None:
            h = val_report.get("val_homolog_nll")
        m = val_report.get("val_masked_msa_probe_kl")
        if h is None or m is None:
            return float("inf")
        hf, mf = float(h), float(m)
        if not (math.isfinite(hf) and math.isfinite(mf)):
            return float("inf")
        return hf + 0.5 * mf
    raise ValueError(f"Unsupported SelectMetric: {metric!r}")


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    nb = device.type == "cuda"
    return {k: (v.to(device=device, non_blocking=nb) if isinstance(v, Tensor) else v) for k, v in batch.items()}


def _rms_scale_from_cond(cond: Tensor, res_mask: Tensor) -> Tensor:
    z_c = cond.to(torch.float32) - cond.to(torch.float32).mean(dim=-1, keepdim=True)
    sq_site = (z_c * z_c).mean(dim=-1)
    rf = res_mask.to(torch.float32)
    mean_sq = (sq_site * rf).sum(dim=-1) / rf.sum(dim=-1).clamp_min(1.0)
    return torch.sqrt(mean_sq + PVVEP08_DEFAULT_RMS_EPS).clamp_min(PVVEP08_DEFAULT_RMS_MIN_SCALE)


def _evo_padded_cond(
    outputs: TowerOutput, batch: dict[str, Any], seqs_bkl: Tensor, res_mask: Tensor, *, drop_hopfield: bool = False,
) -> Tensor:
    assert outputs.j_u_dc is not None and outputs.j_c_p is not None
    device = outputs.h_i.device
    ctx_val = res_mask.unsqueeze(1) & (seqs_bkl >= 0) & (seqs_bkl < NUM_AA_CHANNELS)
    return padded_lowrank_and_gdca_cond_logits(
        outputs.h_i.to(torch.float32),
        outputs.j_u_dc.to(torch.float32),
        outputs.j_c_p.to(torch.float32),
        batch["pair_b"].to(device=device, dtype=torch.long),
        batch["pair_u"].to(device=device, dtype=torch.long),
        batch["pair_v"].to(device=device, dtype=torch.long),
        batch["pair_mask"].to(device=device, dtype=torch.bool),
        seqs_bkl,
        ctx_val,
        gdca_b=batch["gdca_b"].to(device=device, dtype=torch.long),
        gdca_u=batch["gdca_u"].to(device=device, dtype=torch.long),
        gdca_v=batch["gdca_v"].to(device=device, dtype=torch.long),
        gdca_j=batch["gdca_j"].to(device=device, dtype=torch.float32),
        gdca_pair_scale_eff=outputs.gdca_pair_scale_eff,
        hopfield_w=(None if drop_hopfield else outputs.hopfield_w),
        hopfield_gamma_eff=(None if drop_hopfield else outputs.hopfield_gamma_eff),
    )


def _fit_log_t_parabola_min(temps: tuple[float, ...], nlls: list[float]) -> tuple[float, float]:
    """Fits an exact 3-point quadratic minimum in `log(T)` around the lowest grid NLL."""
    best_i = min(range(len(nlls)), key=lambda i: nlls[i])
    if best_i <= 0 or best_i >= len(nlls) - 1:
        return float(temps[best_i]), float(nlls[best_i])
    x0, x1, x2 = math.log(temps[best_i - 1]), math.log(temps[best_i]), math.log(temps[best_i + 1])
    y0, y1, y2 = nlls[best_i - 1], nlls[best_i], nlls[best_i + 1]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) < 1.0e-12:
        return float(temps[best_i]), float(nlls[best_i])
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a <= 1.0e-12:
        return float(temps[best_i]), float(nlls[best_i])
    x_star = max(x0, min(x2, -b / (2.0 * a)))
    c = y1 - a * x1 * x1 - b * x1
    y_star = a * x_star * x_star + b * x_star + c
    return float(math.exp(x_star)), float(min(y1, y_star))


def _eval_worker_init(_worker_id: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    torch.set_num_threads(1)


def _eval_collate_s3d(items: list[Any]) -> dict[str, Any]:
    return dict(collate_struct3d_batch([x for x in items if isinstance(x, Struct3dSampleRecord)]))


def _eval_collate_evo(items: list[Any]) -> dict[str, Any]:
    return dict(collate_evo_v6_padded([x for x in items if isinstance(x, EvoV6SampleRecord)]))


def _iter_eval_batches(
    ds: TowerShardDataset,
    sampler: TokenBudgetBatchSampler,
    *,
    is_s3d: bool,
    device: torch.device,
    num_workers: int,
) -> Iterator[dict[str, Any]]:
    if num_workers <= 0:
        for idxs in sampler.build_batches():
            items = [ds[EpochSampleIndex(i, 0)] for i in idxs]
            yield _eval_collate_s3d(items) if is_s3d else _eval_collate_evo(items)
        return
    sampler.set_epoch(0)
    loader: DataLoader[Any] = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
        multiprocessing_context="forkserver",
        collate_fn=_eval_collate_s3d if is_s3d else _eval_collate_evo,
        worker_init_fn=_eval_worker_init,
    )
    for b_cpu in loader:
        yield dict(b_cpu)


@torch.no_grad()
def evaluate_masked_msa_probe(
    *,
    model: EvoTowerV6,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[SampleIndexMeta],
    model_cfg: EvoV6Config,
    device: torch.device,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    use_bf16: bool = False,
    num_workers: int = 0,
    mask_prob: float = MASKED_MSA_PROBE_PROB,
    seed: int = MASKED_MSA_PROBE_SEED,
    gemme_ind_sidecar_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministic fixed-seed 25%-masked `deep_msa_kl` probe on unseen `val_fold` for `EvoTowerV6` (`h_i`)."""
    if not val_metas:
        return {
            "mask_prob": float(mask_prob), "seed": int(seed), "num_proteins": 0,
            "num_masked_residues": 0, "val_masked_msa_probe_kl": None,
        }

    ds = TowerShardDataset(
        shard_dir=shard_dir, shard_files=shard_files, metas=val_metas,
        tower_kind=TowerKind.EVO_V6, k_neighbors=model_cfg.k_neighbors,
        use_gauss_dca_skip=model_cfg.use_gauss_dca_skip,
        use_blosum_pca4_edge=model_cfg.use_blosum_pca4_edge,
        is_training=False, dropout_cfg=DEFAULT_MODALITY_DROPOUT,
        base_seed=seed, eval_msa_col_mask_prob=mask_prob,
        gemme_ind_sidecar_dir=gemme_ind_sidecar_dir,
    )
    sampler = TokenBudgetBatchSampler(
        metas=val_metas, tower_kind=TowerKind.EVO_V6,
        max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
        max_effective_len=None, stratum_weights=None,
        shuffle=False, bucket_jitter=0.0, include_epoch=(num_workers > 0), pack_mode=False,
    )
    was_training = model.training
    model.eval()
    num_proteins, kl_sum, kl_cnt = 0, 0.0, 0.0
    amp_enabled = use_bf16 and device.type == "cuda"
    try:
        for b_cpu in _iter_eval_batches(ds, sampler, is_s3d=False, device=device, num_workers=num_workers):
            batch = _move_batch(b_cpu, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(batch, materialize_dense_j=False)
            res_mask = batch["res_mask"].to(torch.bool)
            msa_col_masked = batch["msa_col_masked"].to(torch.bool)
            log_p = F.log_softmax(outputs.h_i.to(torch.float32), dim=-1)
            deep_aa = batch["deep_aa_target"].to(torch.float32)
            deep_valid = (
                batch["deep_msa_valid"].to(torch.bool)
                & res_mask
                & batch["has_msa"].to(torch.bool).unsqueeze(1)
                & torch.all(torch.isfinite(deep_aa), dim=-1)
                & msa_col_masked
            )
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(_KL_EPS)
            kl = torch.where(safe_q > 0.0, safe_q * (torch.log(q_c) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
            df = deep_valid.to(torch.float32)
            s_val, c_val = torch.stack([(kl * df).sum(), df.sum()]).cpu().tolist()
            kl_sum += float(s_val)
            kl_cnt += float(c_val)
            num_proteins += int(res_mask.shape[0])
    finally:
        ds.close()
        if was_training:
            model.train()

    return {
        "mask_prob": float(mask_prob),
        "seed": int(seed),
        "num_proteins": num_proteins,
        "num_masked_residues": int(kl_cnt),
        "val_masked_msa_probe_kl": (kl_sum / kl_cnt) if kl_cnt > 0.0 else None,
    }


@torch.no_grad()
def evaluate_validation(
    *,
    model: nn.Module,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[SampleIndexMeta],
    tower_kind: TowerKind,
    model_cfg: Struct3dV4Config | EvoV6Config,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    homolog_k_sub: int = 8,
    device: torch.device,
    use_bf16: bool = False,
    num_workers: int = 0,
    gemme_ind_sidecar_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Runs residue-weighted unseen-fold validation + deterministic 25%-masked MSA probe (EvoV6)."""
    if not val_metas:
        return {
            "tower_kind": tower_kind.value, "num_proteins": 0,
            "val_wt_nll": None, "val_wt_ppl": None, "val_wt_rec": None,
            "val_homolog_nll": None, "val_homolog_nll_hopoff": None,
            "val_wtcond_homolog_nll_t1_hopoff": None, "val_wtcond_t_star_hopoff": None,
            "val_wtcond_homolog_nll_tstar_hopoff": None, "hop_gamma_mean": None, "hop_eff_l2": None,
            "val_deep_msa_kl": None, "val_indel_hmm_bce": None, "val_ins_aa_kl": None,
            "val_logit_rms": None, "val_masked_msa_probe_kl": None, "masked_msa_probe": None,
        }

    is_s3d = tower_kind is TowerKind.STRUCT3D_V4
    max_p = model_cfg.max_partner_nodes if isinstance(model_cfg, Struct3dV4Config) else 0
    ds = TowerShardDataset(
        shard_dir=shard_dir, shard_files=shard_files, metas=val_metas,
        tower_kind=tower_kind, k_neighbors=model_cfg.k_neighbors,
        partner_k_neighbors=(model_cfg.partner_k_neighbors if isinstance(model_cfg, Struct3dV4Config) else 0),
        max_partner_nodes=max_p,
        use_gauss_dca_skip=(model_cfg.use_gauss_dca_skip if isinstance(model_cfg, EvoV6Config) else False),
        use_blosum_pca4_edge=(model_cfg.use_blosum_pca4_edge if isinstance(model_cfg, EvoV6Config) else False),
        is_training=False, dropout_cfg=DEFAULT_MODALITY_DROPOUT,
        partner_dropout_prob=0.0, pocket_dropout_prob=0.0,
        homolog_k_sub=homolog_k_sub, decoupled_masking=False,
        gemme_ind_sidecar_dir=gemme_ind_sidecar_dir,
    )
    sampler = TokenBudgetBatchSampler(
        metas=val_metas, tower_kind=tower_kind,
        max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
        max_effective_len=None, max_partner_nodes=max_p,
        stratum_weights=None, shuffle=False, bucket_jitter=0.0,
        include_epoch=(num_workers > 0), pack_mode=False,
    )

    was_training = model.training
    model.eval()
    amp_enabled = use_bf16 and device.type == "cuda"
    num_proteins, rms_cnt = 0, 0
    sums = [0.0] * 17  # 0..11 base + 12:hom_off_nll, 13:wtcond_tgt_sum, 14:wtcond_cnt, 15:hop_eff_l2_sum, 16:hop_eff_cnt
    n_tgrid = len(_WTCOND_TEMP_GRID)
    wtcond_lse_sums = [0.0] * n_tgrid

    try:
        for b_cpu in _iter_eval_batches(ds, sampler, is_s3d=is_s3d, device=device, num_workers=num_workers):
            batch = _move_batch(b_cpu, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs: TowerOutput = model(batch, materialize_dense_j=False) if isinstance(model, EvoTowerV6) else model(batch)

            res_mask = batch["res_mask"].to(torch.bool)
            aa_u8 = batch["aa_u8"].to(torch.long)
            has_msa = batch["has_msa"].to(torch.bool)
            hom_aa = batch["homolog_aa_u8"].to(torch.long)
            hom_valid = batch["homolog_valid"].to(torch.bool)
            num_proteins += int(res_mask.shape[0])

            active_slots = [s for s in range(int(b_cpu["homolog_valid"].shape[1])) if bool(b_cpu["homolog_valid"][:, s].any().item())]
            if is_s3d:
                assert outputs.j_ij is not None
                k_q = int(outputs.j_ij.shape[2])
                nbr_q, edge_q, _ = quarantine_struct3d_query_edges(
                    batch["nbr_idx"], batch["edge_mask"], batch["rev_edge_slot"],
                    batch["same_chain"], batch["query_lengths"], k_query=k_q,
                )
                seqs_list = [aa_u8.unsqueeze(1)] + ([hom_aa[:, active_slots, :]] if active_slots else [])
                cond_all = potts_conditional_logits_multi(outputs.h_i.to(torch.float32), outputs.j_ij.to(torch.float32), nbr_q, edge_q, torch.cat(seqs_list, dim=1))
                cond_off_all = cond_all
            else:
                seqs_list = [aa_u8.unsqueeze(1)] + ([hom_aa[:, active_slots, :]] if active_slots else [])
                seq_stack = torch.cat(seqs_list, dim=1)
                cond_off_all = _evo_padded_cond(outputs, batch, seq_stack, res_mask, drop_hopfield=True)
                if outputs.hopfield_w is not None and outputs.hopfield_gamma_eff is not None:
                    ctx_v = res_mask.unsqueeze(1) & (seq_stack >= 0) & (seq_stack < NUM_AA_CHANNELS)
                    cond_all = cond_off_all + hopfield_conditional_logits_padded(
                        outputs.hopfield_w, outputs.hopfield_gamma_eff, seq_stack, ctx_v,
                    )
                else:
                    cond_all = cond_off_all

            wt_cond = cond_all[:, 0]
            wt_cond_off = cond_off_all[:, 0]
            sigmas = _rms_scale_from_cond(wt_cond, res_mask)
            wt_log_p = F.log_softmax(wt_cond, dim=-1)
            wt_valid = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
            safe_wt = torch.where(wt_valid, aa_u8, torch.zeros_like(aa_u8))
            wt_nll = -torch.gather(wt_log_p, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
            wt_vf = wt_valid.to(torch.float32)
            wt_cor = ((wt_cond.argmax(dim=-1) == safe_wt) & wt_valid).to(torch.float32)

            h_nll_acc = wt_cond.new_tensor(0.0)
            h_nll_off_acc = wt_cond.new_tensor(0.0)
            h_cnt_acc = wt_cond.new_tensor(0.0)
            wtcond_tgt_acc = wt_cond.new_tensor(0.0)
            wtcond_site_cnt = torch.zeros_like(wt_vf)
            for idx_s, slot in enumerate(active_slots):
                row_ok = hom_valid[:, slot] & has_msa
                h_seq = hom_aa[:, slot, :]
                h_v = res_mask & row_ok.unsqueeze(1) & (h_seq >= 0) & (h_seq < NUM_AA_CHANNELS)
                safe_h = torch.where(h_v, h_seq, torch.zeros_like(h_seq))
                h_lp = F.log_softmax(cond_all[:, 1 + idx_s], dim=-1)
                h_n = -torch.gather(h_lp, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                hf = h_v.to(torch.float32)
                h_nll_acc = h_nll_acc + (h_n * hf).sum()
                h_cnt_acc = h_cnt_acc + hf.sum()
                if not is_s3d:
                    h_lp_off = F.log_softmax(cond_off_all[:, 1 + idx_s], dim=-1)
                    h_n_off = -torch.gather(h_lp_off, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                    h_nll_off_acc = h_nll_off_acc + (h_n_off * hf).sum()
                    tgt_logit = torch.gather(wt_cond_off, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                    wtcond_tgt_acc = wtcond_tgt_acc + (tgt_logit * hf).sum()
                    wtcond_site_cnt = wtcond_site_cnt + hf

            lse_grid_t = []
            if not is_s3d:
                for t_val in _WTCOND_TEMP_GRID:
                    lse_t = torch.logsumexp(wt_cond_off * (1.0 / t_val), dim=-1)
                    lse_grid_t.append((lse_t * wtcond_site_cnt).sum())
            else:
                lse_grid_t = [wt_cond.new_tensor(0.0) for _ in _WTCOND_TEMP_GRID]

            hop_eff_sum_t = wt_cond.new_tensor(0.0)
            hop_eff_cnt_t = wt_cond.new_tensor(0.0)
            if not is_s3d and outputs.hopfield_w is not None:
                rm_f = res_mask.to(torch.float32)
                w_hf = outputs.hopfield_w.to(torch.float32)
                w_site_r = (w_hf * w_hf).mean(dim=-2) * rm_f.unsqueeze(-1)
                if outputs.hopfield_gamma_raw is not None:
                    w_site_r = w_site_r * F.softplus(outputs.hopfield_gamma_raw.to(torch.float32)).view(1, 1, -1)
                hop_eff_sum_t = w_site_r.mean(dim=-1).sum()
                hop_eff_cnt_t = rm_f.sum()

            deep_aa = batch["deep_aa_target"].to(torch.float32)
            deep_v = batch["deep_msa_valid"].to(torch.bool) & res_mask & has_msa.unsqueeze(1) & torch.all(torch.isfinite(deep_aa), dim=-1)
            safe_q = torch.where(deep_v.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            dk = torch.where(safe_q > 0.0, safe_q * (torch.log(safe_q.clamp_min(_KL_EPS)) - wt_log_p), torch.zeros_like(wt_log_p)).sum(dim=-1)
            df = deep_v.to(torch.float32)

            has_col = (batch["aux_site_flags"].to(torch.long) & int(ResidueAuxBits.HAS_MSA_COL)) != 0
            indel_base_v = res_mask & has_msa.unsqueeze(1) & has_col
            _, hmm_s, hmm_c = compute_indel_hmm_simplex_loss_stats_torch(
                outputs.indel_hmm_logits, batch["indel_hmm_trans"], batch["indel_hmm_valid"].to(torch.long), indel_base_v,
            )

            ins_u8 = batch["indel_ins_aa_u8"].to(torch.long)
            ins_v = indel_base_v & (ins_u8.sum(dim=-1) == 255)
            q_ins = torch.where(ins_v.unsqueeze(-1), ins_u8.to(torch.float32) * (1.0 / 255.0), torch.zeros_like(outputs.ins_aa_logits, dtype=torch.float32))
            ins_lp = F.log_softmax(outputs.ins_aa_logits.to(torch.float32), dim=-1)
            ik = torch.where(q_ins > 0.0, q_ins * (torch.log(q_ins.clamp_min(_KL_EPS)) - ins_lp), torch.zeros_like(ins_lp)).sum(dim=-1)
            ivf = ins_v.to(torch.float32)

            vals = torch.stack([
                (wt_nll * wt_vf).sum(), wt_cor.sum(), wt_vf.sum(),
                h_nll_acc, h_cnt_acc, (dk * df).sum(), df.sum(),
                hmm_s, hmm_c, (ik * ivf).sum(), ivf.sum(), sigmas.sum(),
                h_nll_off_acc, wtcond_tgt_acc, wtcond_site_cnt.sum(), hop_eff_sum_t, hop_eff_cnt_t,
                *lse_grid_t,
            ]).cpu().tolist()
            for i_v in range(17):
                sums[i_v] += float(vals[i_v])
            for i_g in range(n_tgrid):
                wtcond_lse_sums[i_g] += float(vals[17 + i_g])
            rms_cnt += int(sigmas.numel())
    finally:
        ds.close()
        if was_training:
            model.train()

    val_wt_nll = (sums[0] / sums[2]) if sums[2] > 0.0 else None
    val_wt_ppl = float(math.exp(min(val_wt_nll, 20.0))) if val_wt_nll is not None else None
    val_wt_rec = (sums[1] / sums[2]) if sums[2] > 0.0 else None
    val_hom_nll = (sums[3] / sums[4]) if sums[4] > 0.0 else None
    val_hom_nll_hopoff = (sums[12] / sums[4]) if (not is_s3d and sums[4] > 0.0) else None
    val_deep_kl = (sums[5] / sums[6]) if sums[6] > 0.0 else None
    val_hmm_bce = (sums[7] / sums[8]) if sums[8] > 0.0 else None
    val_ins_kl = (sums[9] / sums[10]) if sums[10] > 0.0 else None
    val_logit_rms = (sums[11] / float(rms_cnt)) if rms_cnt > 0 else None

    val_wtcond_nll_t1_hopoff: float | None = None
    val_wtcond_t_star_hopoff: float | None = None
    val_wtcond_nll_tstar_hopoff: float | None = None
    if not is_s3d and sums[14] > 0.0:
        nlls_g = [(wtcond_lse_sums[i_g] - sums[13] / _WTCOND_TEMP_GRID[i_g]) / sums[14] for i_g in range(n_tgrid)]
        val_wtcond_nll_t1_hopoff = float(nlls_g[0])
        val_wtcond_t_star_hopoff, val_wtcond_nll_tstar_hopoff = _fit_log_t_parabola_min(_WTCOND_TEMP_GRID, nlls_g)

    hop_gamma_mean: float | None = None
    if isinstance(model, EvoTowerV6) and model.hopfield_gamma_raw is not None:
        hop_gamma_mean = float(F.softplus(model.hopfield_gamma_raw.detach().to(torch.float32)).mean().cpu().item())
    hop_eff_l2_val = (sums[15] / sums[16]) if (not is_s3d and sums[16] > 0.0) else None

    masked_probe: dict[str, Any] | None = None
    val_masked_probe_kl: float | None = None
    if not is_s3d:
        assert isinstance(model, EvoTowerV6) and isinstance(model_cfg, EvoV6Config)
        masked_probe = evaluate_masked_msa_probe(
            model=model, shard_dir=shard_dir, shard_files=shard_files, val_metas=val_metas,
            model_cfg=model_cfg, device=device, eval_max_tokens=eval_max_tokens,
            max_batch_size=max_batch_size, use_bf16=use_bf16, num_workers=num_workers,
            gemme_ind_sidecar_dir=gemme_ind_sidecar_dir,
        )
        val_masked_probe_kl = masked_probe.get("val_masked_msa_probe_kl")

    return {
        "tower_kind": tower_kind.value,
        "num_proteins": num_proteins,
        "val_wt_nll": val_wt_nll,
        "val_wt_ppl": val_wt_ppl,
        "val_wt_rec": val_wt_rec,
        "val_homolog_nll": val_hom_nll,
        "val_homolog_nll_hopoff": val_hom_nll_hopoff,
        "val_wtcond_homolog_nll_t1_hopoff": val_wtcond_nll_t1_hopoff,
        "val_wtcond_t_star_hopoff": val_wtcond_t_star_hopoff,
        "val_wtcond_homolog_nll_tstar_hopoff": val_wtcond_nll_tstar_hopoff,
        "hop_gamma_mean": hop_gamma_mean,
        "hop_eff_l2": hop_eff_l2_val,
        "val_deep_msa_kl": val_deep_kl,
        "val_indel_hmm_bce": val_hmm_bce,
        "val_ins_aa_kl": val_ins_kl,
        "val_logit_rms": val_logit_rms,
        "val_masked_msa_probe_kl": val_masked_probe_kl,
        "masked_msa_probe": masked_probe,
    }


def validate_resume_compat(
    ckpt: dict[str, Any],
    model_cfg: Struct3dV4Config | EvoV6Config,
    train_cfg: Any,
    *,
    current_fold_override_sha256: str | None,
) -> None:
    """Fail-closed `--resume` compatibility check across arch, tower, dims, optimizer, split, & select metric."""
    tk: TowerKind = train_cfg.tower_kind
    expected_arch = STRUCT3D_V4_MODEL_ARCH if tk is TowerKind.STRUCT3D_V4 else EVO_V6_MODEL_ARCH
    saved_arch = ckpt.get("model_arch") or (ckpt.get("model_config") or {}).get("model_arch")
    if str(saved_arch) != expected_arch:
        raise ValueError(f"--resume model_arch mismatch: checkpoint has {saved_arch!r}, expected {expected_arch!r}")
    saved_tower = ckpt.get("tower_kind") or (ckpt.get("train_config") or {}).get("tower_kind")
    if str(saved_tower) != tk.value:
        raise ValueError(f"--resume tower_kind mismatch: checkpoint has {saved_tower!r}, expected {tk.value!r}")

    saved_cfg, cur_cfg = ckpt.get("model_config") or {}, model_cfg.to_dict()
    int_keys = [
        "hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden",
        "global_ctx_bottleneck", "num_layers", "k_neighbors", "max_rel_pos",
    ]
    if tk is TowerKind.STRUCT3D_V4:
        int_keys.extend(["partner_k_neighbors", "max_partner_nodes", "num_rbf"])
    else:
        int_keys.extend(["j_low_rank", "hopfield_rank"])
    for key in int_keys:
        if int(saved_cfg.get(key, -1)) != int(cur_cfg[key]):
            raise ValueError(f"--resume model_config.{key} mismatch: checkpoint has {saved_cfg.get(key)!r}, current has {cur_cfg[key]!r}")
    if tk is TowerKind.EVO_V6:
        for bkey in ("use_gauss_dca_skip", "use_blosum_pca4_edge"):
            if bool(saved_cfg.get(bkey, False)) != bool(cur_cfg.get(bkey, False)):
                raise ValueError(
                    f"--resume model_config.{bkey} mismatch: checkpoint has {saved_cfg.get(bkey)!r}, current has {cur_cfg.get(bkey)!r}"
                )

    saved_t = ckpt.get("train_config") or {}
    if int(saved_t.get("val_fold", -1)) != int(train_cfg.val_fold):
        raise ValueError(f"--resume val_fold mismatch: checkpoint has {saved_t.get('val_fold')!r}, current has {train_cfg.val_fold}")
    cur_opt = train_cfg.optimizer_kind.value if hasattr(train_cfg.optimizer_kind, "value") else str(train_cfg.optimizer_kind)
    saved_opt = saved_t.get("optimizer_kind")
    if saved_opt is not None and str(saved_opt) != cur_opt:
        raise ValueError(f"--resume optimizer_kind mismatch: checkpoint has {saved_opt!r}, current has {cur_opt!r}")
    saved_metric = ckpt.get("select_metric_name", ckpt.get("select_metric", saved_t.get("select_metric")))
    expected_metric = train_cfg.resolved_select_metric.value
    if str(saved_metric) != expected_metric:
        raise ValueError(f"--resume select_metric_name mismatch: checkpoint has {saved_metric!r}, current has {expected_metric!r}")
    saved_fo_sha = ckpt.get("fold_override_sha256") or saved_t.get("fold_override_sha256")
    eff_cur_fo_sha = (
        current_fold_override_sha256
        if current_fold_override_sha256 is not None
        else train_cfg.fold_override_sha256
    )
    validate_fold_override_sha256_match(saved_fo_sha, eff_cur_fo_sha, context="--resume")
