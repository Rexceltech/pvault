# SPDX-License-Identifier: AGPL-3.0-or-later
"""3-regime unseen-fold evaluator & bimodal monotonicity gate for PVVEP01 checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.nn.functional as F

from .constants import (
    AuxPresenceFlags,
    ModalityRegime,
    NUM_AA_CHANNELS,
    ResidueAuxBits,
    VepCorpusStratum,
)
from .features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    SampleIndexMeta,
    TokenBudgetBatchSampler,
    VepShardTorchDataset,
    collate_vep_batch,
    scan_corpus_metadata,
)
from .losses import VepLossWeights, compute_vep_losses
from .model import VepModelConfig, VepPottsGnn, potts_conditional_logits

_STRATUM_NAMES: dict[int, str] = {
    int(VepCorpusStratum.PDB100): "pdb100",
    int(VepCorpusStratum.AFDB_SWISSPROT): "afdb_swissprot",
    int(VepCorpusStratum.MSA_ONLY): "msa_only",
}

MASKED_MSA_PROBE_PROB: float = 0.25
MASKED_MSA_PROBE_SEED: int = 20260125


class EvalMode(str, Enum):
    """Explicit validation mode distinguishing full 3-regime passes from fast off-epoch checks."""

    FULL_3_REGIME = "full_3_regime"
    FAST_DUAL_ONLY = "fast_dual_only"


def shutdown_dataloader_workers(loader: DataLoader | None) -> None:
    """Deterministically shuts down any active persistent worker pool on a PyTorch DataLoader."""
    if loader is None:
        return
    it = getattr(loader, "_iterator", None)
    if it is not None:
        shutdown = getattr(it, "_shutdown_workers", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass
        try:
            loader._iterator = None  # type: ignore[attr-defined]
        except Exception:
            pass


def compute_auroc_numpy(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Vectorized exact Mann-Whitney U AUROC in pure NumPy (zero Python loops, zero sklearn)."""
    y = np.asarray(labels, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Vectorized average ranks for tied scores
    edges = np.flatnonzero(np.concatenate(([True], s_sorted[1:] != s_sorted[:-1], [True])))
    avg_ranks = 0.5 * (edges[:-1] + edges[1:] - 1) + 1.0
    ranks = np.repeat(avg_ranks, np.diff(edges))
    pos_rank_sum = float(ranks[y_sorted].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@dataclass
class _RegimeAccumulator:
    wt_nll_sum: float = 0.0
    wt_correct: float = 0.0
    wt_count: float = 0.0
    hom_nll_sum: float = 0.0
    hom_count: float = 0.0
    deep_kl_sum: float = 0.0
    deep_count: float = 0.0
    indel_bce_sum: float = 0.0
    indel_count: float = 0.0
    num_proteins: int = 0
    # Per-stratum WT NLL / accuracy
    stratum_nll: dict[str, float] = None  # type: ignore[assignment]
    stratum_correct: dict[str, float] = None  # type: ignore[assignment]
    stratum_count: dict[str, float] = None  # type: ignore[assignment]
    # Bounded reservoirs for AUROC metrics (up to 200k sites)
    del_scores: list[np.ndarray] = None  # type: ignore[assignment]
    del_labels: list[np.ndarray] = None  # type: ignore[assignment]
    iface_scores: list[np.ndarray] = None  # type: ignore[assignment]
    iface_labels: list[np.ndarray] = None  # type: ignore[assignment]
    func_scores: list[np.ndarray] = None  # type: ignore[assignment]
    func_labels: list[np.ndarray] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.stratum_nll = {}
        self.stratum_correct = {}
        self.stratum_count = {}
        self.del_scores = []
        self.del_labels = []
        self.iface_scores = []
        self.iface_labels = []
        self.func_scores = []
        self.func_labels = []

    def finalize(self) -> dict[str, Any]:
        wt_nll = self.wt_nll_sum / max(self.wt_count, 1.0)
        wt_ppl = math.exp(min(wt_nll, 20.0)) if self.wt_count > 0.0 else float("nan")
        wt_acc = self.wt_correct / max(self.wt_count, 1.0)
        hom_nll = self.hom_nll_sum / max(self.hom_count, 1.0) if self.hom_count > 0.0 else None
        deep_kl = self.deep_kl_sum / max(self.deep_count, 1.0) if self.deep_count > 0.0 else None
        indel_bce = self.indel_bce_sum / max(self.indel_count, 1.0) if self.indel_count > 0.0 else None

        del_auroc = (
            compute_auroc_numpy(np.concatenate(self.del_scores), np.concatenate(self.del_labels))
            if self.del_scores
            else None
        )
        iface_auroc = (
            compute_auroc_numpy(np.concatenate(self.iface_scores), np.concatenate(self.iface_labels))
            if self.iface_scores
            else None
        )
        func_auroc = (
            compute_auroc_numpy(np.concatenate(self.func_scores), np.concatenate(self.func_labels))
            if self.func_scores
            else None
        )

        by_stratum: dict[str, dict[str, float]] = {}
        for s_name, cnt in self.stratum_count.items():
            if cnt > 0.0:
                snll = self.stratum_nll[s_name] / cnt
                by_stratum[s_name] = {
                    "wt_nll": snll,
                    "wt_perplexity": math.exp(min(snll, 20.0)),
                    "wt_recovery": self.stratum_correct[s_name] / cnt,
                    "residues": cnt,
                }

        return {
            "num_proteins": self.num_proteins,
            "num_residues": int(self.wt_count),
            "wt_nll": wt_nll,
            "wt_perplexity": wt_ppl,
            "wt_recovery": wt_acc,
            "homolog_nll": hom_nll,
            "deep_msa_kl": deep_kl,
            "indel_bce": indel_bce,
            "del_auroc": del_auroc,
            "aux_interface_auroc": iface_auroc,
            "aux_func_site_auroc": func_auroc,
            "by_stratum": by_stratum,
        }


@torch.no_grad()
def evaluate_cohort_regime(
    model: nn.Module,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    metas: list[SampleIndexMeta],
    *,
    regime: ModalityRegime,
    device: torch.device,
    graph_cfg: DualGraphConfig,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    num_workers: int = 0,
    use_bf16: bool = False,
    compute_aux_metrics: bool = True,
    multiprocessing_context: Any = None,
    loader: DataLoader | None = None,
) -> dict[str, Any]:
    """Evaluates `model` (compiled or unwrapped) on a cohort under a fixed `ModalityRegime` (`<= 2048` uncropped)."""
    acc = _RegimeAccumulator()
    if not metas:
        return acc.finalize()

    owned_ds: VepShardTorchDataset | None = None
    if loader is None:
        owned_ds = VepShardTorchDataset(
            shard_dir=shard_dir,
            shard_files=shard_files,
            metas=metas,
            is_training=False,
            forced_regime=regime,
            graph_cfg=graph_cfg,
            dropout_cfg=ModalityDropoutConfig(),
        )
        sampler = TokenBudgetBatchSampler(
            metas=metas,
            max_tokens=eval_max_tokens,
            max_batch_size=max_batch_size,
            max_effective_len=None,  # Uncropped <= 2048 in validation!
            stratum_weights=None,
            shuffle=False,
            bucket_jitter=0.0,
        )
        active_loader: DataLoader = DataLoader(
            owned_ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_vep_batch,
            pin_memory=(device.type == "cuda"),
            multiprocessing_context=(multiprocessing_context if num_workers > 0 else None),
        )
    else:
        active_loader = loader

    was_training = model.training
    model.eval()
    auroc_cap = 200_000
    del_seen = 0
    iface_seen = 0
    func_seen = 0
    try:
        for batch_cpu in active_loader:
            batch = _move_batch(batch_cpu, device)
            amp_enabled = use_bf16 and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(batch, return_aux=compute_aux_metrics)

            h_i = outputs.h_i.to(torch.float32)
            j_ij = outputs.J_ij.to(torch.float32)
            indel_logits = outputs.indel_logits.to(torch.float32)

            res_mask = batch["res_mask"]
            nbr_idx = batch["nbr_idx"]
            edge_mask = batch["edge_mask"]
            aa_u8 = batch["aa_u8"]
            aux_flags = batch["aux_flags"]
            aux_site_flags = batch["aux_site_flags"]
            aux_cont = batch["aux_cont"]
            strata_cpu = batch_cpu["strata"].tolist()
            active_h_slots = [
                h_slot
                for h_slot in range(int(batch_cpu["homolog_valid"].shape[1]))
                if bool(batch_cpu["homolog_valid"][:, h_slot].any().item())
            ]

            acc.num_proteins += int(res_mask.shape[0])

            # WT conditional Potts NLL + native AA recovery (vectorized per-sample transfer: 1 sync/batch)
            wt_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, aa_u8)
            wt_valid = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
            safe_aa = torch.where(wt_valid, aa_u8, torch.zeros_like(aa_u8))
            log_p = F.log_softmax(wt_cond, dim=-1)
            nll_tok = -torch.gather(log_p, dim=-1, index=safe_aa.unsqueeze(-1)).squeeze(-1)
            pred_aa = wt_cond.argmax(dim=-1)
            correct_tok = ((pred_aa == safe_aa) & wt_valid).to(torch.float32)
            vf = wt_valid.to(torch.float32)

            per_sample_stats = torch.stack(
                [vf.sum(dim=1), (nll_tok * vf).sum(dim=1), correct_tok.sum(dim=1)],
                dim=-1,
            ).cpu().tolist()
            for s_id, (cnt_b, nll_b, cor_b) in zip(strata_cpu, per_sample_stats):
                if cnt_b > 0.0:
                    acc.wt_count += cnt_b
                    acc.wt_nll_sum += nll_b
                    acc.wt_correct += cor_b
                    s_name = _STRATUM_NAMES.get(int(s_id), "other")
                    acc.stratum_nll[s_name] = acc.stratum_nll.get(s_name, 0.0) + nll_b
                    acc.stratum_correct[s_name] = acc.stratum_correct.get(s_name, 0.0) + cor_b
                    acc.stratum_count[s_name] = acc.stratum_count.get(s_name, 0.0) + cnt_b

            # Multi-homolog Potts NLL (CPU-filtered slots, single scalar reduction)
            homolog_aa = batch["homolog_aa_u8"]
            homolog_valid = batch["homolog_valid"]
            if active_h_slots:
                hom_nll_acc = h_i.new_tensor(0.0)
                hom_cnt_acc = h_i.new_tensor(0.0)
                for h_slot in active_h_slots:
                    rv = homolog_valid[:, h_slot]
                    h_seq = homolog_aa[:, h_slot, :]
                    h_valid = res_mask & rv.unsqueeze(1) & (h_seq >= 0) & (h_seq < NUM_AA_CHANNELS)
                    safe_h = torch.where(h_valid, h_seq, torch.zeros_like(h_seq))
                    h_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, h_seq)
                    h_lp = F.log_softmax(h_cond, dim=-1)
                    h_nll = -torch.gather(h_lp, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                    hf = h_valid.to(torch.float32)
                    hom_nll_acc = hom_nll_acc + (h_nll * hf).sum()
                    hom_cnt_acc = hom_cnt_acc + hf.sum()
                hn_v, hc_v = torch.stack([hom_nll_acc, hom_cnt_acc]).cpu().tolist()
                acc.hom_nll_sum += hn_v
                acc.hom_count += hc_v

            # Deep-MSA KL + Indel BCE (single combined scalar transfer)
            deep_aa = batch["deep_aa_target"]
            deep_finite = torch.all(torch.isfinite(deep_aa), dim=-1)
            deep_valid = batch["deep_msa_valid"] & res_mask & deep_finite
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(1.0e-7)
            kl = torch.where(safe_q > 0.0, safe_q * (torch.log(q_c) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
            df = deep_valid.to(torch.float32)

            indel_raw = aux_cont[:, :, 2:4]
            indel_valid = (
                res_mask
                & ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
                & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
                & torch.all(torch.isfinite(indel_raw), dim=-1)
            )
            iv_m = indel_valid.unsqueeze(-1)
            safe_ind_tgt = torch.where(iv_m, indel_raw, torch.zeros_like(indel_raw)).clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(indel_logits, safe_ind_tgt, reduction="none")
            ivf = iv_m.to(torch.float32)

            dk_s, dk_c, ib_s, ib_c = torch.stack(
                [(kl * df).sum(), df.sum(), (bce * ivf).sum(), ivf.sum() * 2.0]
            ).cpu().tolist()
            acc.deep_kl_sum += dk_s
            acc.deep_count += dk_c
            acc.indel_bce_sum += ib_s
            acc.indel_count += ib_c

            # Strictly bounded independent per-metric AUROC reservoirs (each <= 200k sites)
            if del_seen < auroc_cap and ib_c > 0.0:
                rem = auroc_cap - del_seen
                del_s = indel_logits[:, :, 0][indel_valid][:rem].detach().cpu().numpy()
                del_y = (safe_ind_tgt[:, :, 0][indel_valid][:rem] >= 0.10).detach().cpu().numpy()
                if del_s.size > 0:
                    acc.del_scores.append(del_s)
                    acc.del_labels.append(del_y)
                    del_seen += int(del_s.size)

            if compute_aux_metrics and outputs.aux is not None:
                if iface_seen < auroc_cap:
                    m_iface = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOASSEMBLY_INTERFACE)) != 0).unsqueeze(1)
                    rem = auroc_cap - iface_seen
                    sc_if = outputs.aux.interface_logits[m_iface][:rem].detach().cpu().numpy()
                    if sc_if.size > 0:
                        y_if = ((aux_site_flags & int(ResidueAuxBits.BIOASSEMBLY_INTERFACE)) != 0)[m_iface][:rem].detach().cpu().numpy()
                        acc.iface_scores.append(sc_if)
                        acc.iface_labels.append(y_if)
                        iface_seen += int(sc_if.size)
                if func_seen < auroc_cap:
                    m_sprot = res_mask & ((aux_flags & int(AuxPresenceFlags.SPROT_ACTIVE_SITE)) != 0).unsqueeze(1)
                    rem = auroc_cap - func_seen
                    sc_sp = outputs.aux.func_site_logits[:, :, 2:4].max(dim=-1).values[m_sprot][:rem].detach().cpu().numpy()
                    if sc_sp.size > 0:
                        y_sp = (
                            ((aux_site_flags & int(ResidueAuxBits.SPROT_ACT_SITE | ResidueAuxBits.SPROT_BINDING)) != 0)[m_sprot][:rem]
                            .detach().cpu().numpy()
                        )
                        acc.func_scores.append(sc_sp)
                        acc.func_labels.append(y_sp)
                        func_seen += int(sc_sp.size)
    finally:
        if owned_ds is not None:
            owned_ds.close()
        if was_training:
            model.train()

    return acc.finalize()


@torch.no_grad()
def evaluate_masked_msa_probe(
    model: nn.Module,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    metas: list[SampleIndexMeta],
    *,
    device: torch.device,
    graph_cfg: DualGraphConfig,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    num_workers: int = 0,
    use_bf16: bool = False,
    multiprocessing_context: Any = None,
    mask_prob: float = MASKED_MSA_PROBE_PROB,
    seed: int = MASKED_MSA_PROBE_SEED,
) -> dict[str, Any]:
    """Isolated deterministically seeded `3d_plus_msa_masked25` probe (`INV-V12-HONEST-SELECT-1`).

    Runs strictly on full-eval epochs with `mask_prob` (25%) MSA column masking (zeroing all 3
    shell profiles & all 4 column scalars) while leaving all primary regimes and `monotonicity_gate`
    100% unmasked. Records masked-only `deep_msa_kl`, `indel_bce`, and `del_auroc`.
    """
    if not metas:
        return {
            "regime": "3d_plus_msa_masked25",
            "mask_prob": float(mask_prob),
            "seed": int(seed),
            "num_proteins": 0,
            "num_masked_deep_residues": 0,
            "num_masked_indel_residues": 0,
            "deep_msa_kl": None,
            "indel_bce": None,
            "del_auroc": None,
        }

    owned_ds = VepShardTorchDataset(
        shard_dir=shard_dir,
        shard_files=shard_files,
        metas=metas,
        is_training=False,
        forced_regime=ModalityRegime.DUAL_3D_MSA,
        graph_cfg=graph_cfg,
        dropout_cfg=ModalityDropoutConfig(),
        base_seed=seed,
        eval_msa_col_mask_prob=mask_prob,
    )
    sampler = TokenBudgetBatchSampler(
        metas=metas,
        max_tokens=eval_max_tokens,
        max_batch_size=max_batch_size,
        max_effective_len=None,
        stratum_weights=None,
        shuffle=False,
        bucket_jitter=0.0,
    )
    loader: DataLoader = DataLoader(
        owned_ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_vep_batch,
        pin_memory=(device.type == "cuda"),
        multiprocessing_context=(multiprocessing_context if num_workers > 0 else None),
    )

    was_training = model.training
    model.eval()
    num_proteins = 0
    deep_kl_sum = 0.0
    deep_count = 0.0
    indel_bce_sum = 0.0
    indel_count = 0.0
    indel_sites = 0.0
    del_scores: list[np.ndarray] = []
    del_labels: list[np.ndarray] = []
    auroc_cap = 200_000
    del_seen = 0
    try:
        for batch_cpu in loader:
            batch = _move_batch(batch_cpu, device)
            amp_enabled = use_bf16 and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(batch, return_aux=False)

            h_i = outputs.h_i.to(torch.float32)
            j_ij = outputs.J_ij.to(torch.float32)
            indel_logits = outputs.indel_logits.to(torch.float32)

            res_mask = batch["res_mask"]
            nbr_idx = batch["nbr_idx"]
            edge_mask = batch["edge_mask"]
            aa_u8 = batch["aa_u8"]
            aux_flags = batch["aux_flags"]
            aux_site_flags = batch["aux_site_flags"]
            aux_cont = batch["aux_cont"]
            msa_col_masked = batch["msa_col_masked"].to(torch.bool)

            num_proteins += int(res_mask.shape[0])

            wt_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, aa_u8)
            log_p = F.log_softmax(wt_cond, dim=-1)

            deep_aa = batch["deep_aa_target"]
            deep_finite = torch.all(torch.isfinite(deep_aa), dim=-1)
            deep_valid = batch["deep_msa_valid"] & res_mask & deep_finite & msa_col_masked
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(1.0e-7)
            kl = torch.where(safe_q > 0.0, safe_q * (torch.log(q_c) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
            df = deep_valid.to(torch.float32)

            indel_raw = aux_cont[:, :, 2:4]
            indel_valid = (
                res_mask
                & ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
                & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
                & torch.all(torch.isfinite(indel_raw), dim=-1)
                & msa_col_masked
            )
            iv_m = indel_valid.unsqueeze(-1)
            safe_ind_tgt = torch.where(iv_m, indel_raw, torch.zeros_like(indel_raw)).clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(indel_logits, safe_ind_tgt, reduction="none")
            ivf = iv_m.to(torch.float32)

            dk_s, dk_c, ib_s, ib_c, is_c = torch.stack(
                [(kl * df).sum(), df.sum(), (bce * ivf).sum(), ivf.sum() * 2.0, ivf.sum()]
            ).cpu().tolist()
            deep_kl_sum += dk_s
            deep_count += dk_c
            indel_bce_sum += ib_s
            indel_count += ib_c
            indel_sites += is_c

            if del_seen < auroc_cap and is_c > 0.0:
                rem = auroc_cap - del_seen
                del_s = indel_logits[:, :, 0][indel_valid][:rem].detach().cpu().numpy()
                del_y = (safe_ind_tgt[:, :, 0][indel_valid][:rem] >= 0.10).detach().cpu().numpy()
                if del_s.size > 0:
                    del_scores.append(del_s)
                    del_labels.append(del_y)
                    del_seen += int(del_s.size)
    finally:
        owned_ds.close()
        if was_training:
            model.train()

    del_auroc = (
        compute_auroc_numpy(np.concatenate(del_scores), np.concatenate(del_labels))
        if del_scores
        else None
    )
    return {
        "regime": "3d_plus_msa_masked25",
        "mask_prob": float(mask_prob),
        "seed": int(seed),
        "num_proteins": num_proteins,
        "num_masked_deep_residues": int(deep_count),
        "num_masked_indel_residues": int(indel_sites),
        "deep_msa_kl": (deep_kl_sum / deep_count) if deep_count > 0.0 else None,
        "indel_bce": (indel_bce_sum / indel_count) if indel_count > 0.0 else None,
        "del_auroc": del_auroc,
    }


def evaluate_three_regimes(
    model: nn.Module,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[SampleIndexMeta],
    *,
    device: torch.device,
    graph_cfg: DualGraphConfig,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    num_workers: int = 0,
    use_bf16: bool = False,
    multiprocessing_context: Any = None,
) -> dict[str, Any]:
    """Runs 3-regime evaluation isolating bimodal monotonicity cohort from unimodal strata."""
    bimodal = [m for m in val_metas if m.has_3d and m.has_msa]
    msa_only_cohort = [m for m in val_metas if (not m.has_3d) and m.has_msa]
    orphan_3d_cohort = [m for m in val_metas if m.has_3d and (not m.has_msa)]

    if bimodal and num_workers > 0:
        # Share one transient persistent worker pool across all 3 bimodal regime passes (eliminates 2 pool respawns).
        bimodal_ds = VepShardTorchDataset(
            shard_dir=shard_dir,
            shard_files=shard_files,
            metas=bimodal,
            is_training=False,
            forced_regime=ModalityRegime.DUAL_3D_MSA,
            graph_cfg=graph_cfg,
            dropout_cfg=ModalityDropoutConfig(),
        )
        bimodal_sampler = TokenBudgetBatchSampler(
            metas=bimodal,
            max_tokens=eval_max_tokens,
            max_batch_size=max_batch_size,
            max_effective_len=None,
            stratum_weights=None,
            shuffle=False,
            bucket_jitter=0.0,
            forced_regime=ModalityRegime.DUAL_3D_MSA,
        )
        bimodal_loader = DataLoader(
            bimodal_ds,
            batch_sampler=bimodal_sampler,
            num_workers=num_workers,
            collate_fn=collate_vep_batch,
            pin_memory=(device.type == "cuda"),
            persistent_workers=True,
            multiprocessing_context=multiprocessing_context,
        )
        try:
            bimodal_sampler.set_forced_regime(ModalityRegime.DUAL_3D_MSA)
            res_dual = evaluate_cohort_regime(
                model, shard_dir, shard_files, bimodal,
                regime=ModalityRegime.DUAL_3D_MSA, device=device, graph_cfg=graph_cfg,
                eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
                num_workers=num_workers, use_bf16=use_bf16,
                multiprocessing_context=multiprocessing_context, loader=bimodal_loader,
            )
            bimodal_sampler.set_forced_regime(ModalityRegime.STRUCT_3D_ONLY)
            res_3d = evaluate_cohort_regime(
                model, shard_dir, shard_files, bimodal,
                regime=ModalityRegime.STRUCT_3D_ONLY, device=device, graph_cfg=graph_cfg,
                eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
                num_workers=num_workers, use_bf16=use_bf16,
                multiprocessing_context=multiprocessing_context, loader=bimodal_loader,
            )
            bimodal_sampler.set_forced_regime(ModalityRegime.MSA_ONLY)
            res_msa = evaluate_cohort_regime(
                model, shard_dir, shard_files, bimodal,
                regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
                eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
                num_workers=num_workers, use_bf16=use_bf16,
                multiprocessing_context=multiprocessing_context, loader=bimodal_loader,
            )
        finally:
            shutdown_dataloader_workers(bimodal_loader)
            bimodal_ds.close()
    else:
        res_dual = evaluate_cohort_regime(
            model, shard_dir, shard_files, bimodal,
            regime=ModalityRegime.DUAL_3D_MSA, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
        res_3d = evaluate_cohort_regime(
            model, shard_dir, shard_files, bimodal,
            regime=ModalityRegime.STRUCT_3D_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
        res_msa = evaluate_cohort_regime(
            model, shard_dir, shard_files, bimodal,
            regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )

    unimodal: dict[str, Any] = {}
    if msa_only_cohort:
        unimodal["msa_only_native"] = evaluate_cohort_regime(
            model, shard_dir, shard_files, msa_only_cohort,
            regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
    if orphan_3d_cohort:
        unimodal["orphan_3d_native"] = evaluate_cohort_regime(
            model, shard_dir, shard_files, orphan_3d_cohort,
            regime=ModalityRegime.STRUCT_3D_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )

    masked_probe = evaluate_masked_msa_probe(
        model,
        shard_dir,
        shard_files,
        bimodal,
        device=device,
        graph_cfg=graph_cfg,
        eval_max_tokens=eval_max_tokens,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        use_bf16=use_bf16,
        multiprocessing_context=multiprocessing_context,
    )

    dual_nll = float(res_dual["wt_nll"])
    nll_3d = float(res_3d["wt_nll"])
    nll_msa = float(res_msa["wt_nll"])
    monotonic = (
        len(bimodal) > 0
        and math.isfinite(dual_nll)
        and math.isfinite(nll_3d)
        and math.isfinite(nll_msa)
        and (dual_nll < nll_3d)
        and (dual_nll < nll_msa)
    )

    return {
        "eval_mode": EvalMode.FULL_3_REGIME.value,
        "cohort_counts": {
            "total_val": len(val_metas),
            "bimodal_3d_and_msa": len(bimodal),
            "unimodal_msa_only": len(msa_only_cohort),
            "unimodal_orphan_3d": len(orphan_3d_cohort),
        },
        "bimodal_regimes": {
            "3d_plus_msa": res_dual,
            "3d_only": res_3d,
            "msa_only": res_msa,
        },
        "unimodal_strata": unimodal,
        "masked_msa_probe": masked_probe,
        "monotonicity_gate": {
            "cohort": "bimodal_3d_and_msa",
            "checked_this_epoch": True,
            "dual_wt_nll": dual_nll,
            "struct3d_wt_nll": nll_3d,
            "msa_only_wt_nll": nll_msa,
            "dual_beats_3d": dual_nll < nll_3d,
            "dual_beats_msa": dual_nll < nll_msa,
            "passed": monotonic,
        },
    }


def evaluate_fast_dual_only(
    model: nn.Module,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[SampleIndexMeta],
    *,
    device: torch.device,
    graph_cfg: DualGraphConfig,
    eval_max_tokens: int = 16_384,
    max_batch_size: int = 32,
    num_workers: int = 0,
    use_bf16: bool = False,
    multiprocessing_context: Any = None,
    last_checked_epoch: int | None = None,
    last_checked_passed: bool | None = None,
) -> dict[str, Any]:
    """Fast off-epoch validation running only bimodal `3D+MSA` (for per-epoch `best.pt` tracking).

    Falls back to `msa_only_native` when the validation slice contains zero bimodal records so
    primary checkpoint selection remains consistent.
    """
    bimodal = [m for m in val_metas if m.has_3d and m.has_msa]
    msa_only_cohort = [m for m in val_metas if (not m.has_3d) and m.has_msa]
    orphan_3d_cohort = [m for m in val_metas if m.has_3d and (not m.has_msa)]

    res_dual = evaluate_cohort_regime(
        model, shard_dir, shard_files, bimodal,
        regime=ModalityRegime.DUAL_3D_MSA, device=device, graph_cfg=graph_cfg,
        eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
        num_workers=num_workers, use_bf16=use_bf16,
        multiprocessing_context=multiprocessing_context,
    )
    unimodal: dict[str, Any] = {}
    if not bimodal and msa_only_cohort:
        unimodal["msa_only_native"] = evaluate_cohort_regime(
            model, shard_dir, shard_files, msa_only_cohort,
            regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )

    dual_nll = float(res_dual["wt_nll"])
    return {
        "eval_mode": EvalMode.FAST_DUAL_ONLY.value,
        "cohort_counts": {
            "total_val": len(val_metas),
            "bimodal_3d_and_msa": len(bimodal),
            "unimodal_msa_only": len(msa_only_cohort),
            "unimodal_orphan_3d": len(orphan_3d_cohort),
        },
        "bimodal_regimes": {
            "3d_plus_msa": res_dual,
            "3d_only": None,
            "msa_only": None,
        },
        "unimodal_strata": unimodal,
        "masked_msa_probe": None,
        "monotonicity_gate": {
            "cohort": "bimodal_3d_and_msa",
            "checked_this_epoch": False,
            "dual_wt_nll": dual_nll,
            "struct3d_wt_nll": None,
            "msa_only_wt_nll": None,
            "dual_beats_3d": None,
            "dual_beats_msa": None,
            "passed": None,
            "last_checked_epoch": last_checked_epoch,
            "last_checked_passed": last_checked_passed,
        },
    }


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    *,
    device: torch.device,
    use_raw_weights: bool = False,
) -> tuple[VepPottsGnn, dict[str, Any]]:
    """Loads unwrapped VepPottsGnn using authoritative EMA weights unless `--use-raw-weights`."""
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = VepModelConfig.from_dict(payload["model_config"])
    model = VepPottsGnn(cfg)
    if not use_raw_weights and payload.get("ema_state_dict") is not None:
        raw_sd = payload["ema_state_dict"]
        weights_src = "ema"
    else:
        raw_sd = payload["model_state_dict"]
        weights_src = payload.get("weights_source", "raw")
    clean_sd = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in raw_sd.items()
    }
    model.load_state_dict(clean_sd, strict=True)
    model.to(device)
    model.eval()
    return model, {"weights_source": weights_src, "epoch": payload.get("epoch"), "global_step": payload.get("global_step")}


@torch.no_grad()
def benchmark_single_chain_latency(
    model: nn.Module,
    device: torch.device,
    seq_len: int = 256,
    iters: int = 5,
) -> dict[str, float]:
    """Measures single-chain 1-pass forward latency (ms/protein) for `L=seq_len`."""
    from .constants import VEP_BASE_NODE_DIM

    k = getattr(model, "_orig_mod", model).cfg.k_neighbors
    batch = {
        "res_mask": torch.ones((1, seq_len), dtype=torch.bool, device=device),
        "base_node_feat": torch.zeros((1, seq_len, VEP_BASE_NODE_DIM), dtype=torch.float32, device=device),
        "coord_n_ca_c_o": torch.randn((1, seq_len, 4, 3), dtype=torch.float32, device=device),
        "coord_mask": torch.ones((1, seq_len), dtype=torch.bool, device=device),
        "regimes": torch.zeros((1,), dtype=torch.long, device=device),
        "nbr_idx": torch.randint(0, seq_len, (1, seq_len, k), dtype=torch.long, device=device),
        "edge_mask": torch.ones((1, seq_len, k), dtype=torch.bool, device=device),
        "has_3d_edge": torch.ones((1, seq_len, k), dtype=torch.bool, device=device),
        "rev_edge_slot": torch.zeros((1, seq_len, k), dtype=torch.long, device=device),
        "apc_mi_val": torch.zeros((1, seq_len, k), dtype=torch.float32, device=device),
    }
    model.eval()
    # Warmup
    _ = model(batch, return_aux=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(max(iters, 1)):
        t0 = time.perf_counter()
        _ = model(batch, return_aux=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "seq_len": float(seq_len),
        "median_ms": float(np.median(times)),
        "mean_ms": float(np.mean(times)),
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="3-regime unseen-fold PVVEP01 evaluator & monotonicity gate.")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint (best.pt or last.pt)")
    parser.add_argument("--shards-dir", required=True, help="PVVSHD01 shards directory")
    parser.add_argument("--val-fold", type=int, default=1, help="Held-out fold to evaluate (default: 1)")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap for fast smoke evaluation")
    parser.add_argument("--eval-max-tokens", type=int, default=16_384, help="Strict padded B * L_max token budget")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--amp", default="none", choices=("bf16", "none"))
    parser.add_argument("--use-raw-weights", action="store_true", help="Evaluate raw weights instead of EMA")
    parser.add_argument("--bench-latency", action="store_true", help="Include single-chain L=256 latency benchmark")
    parser.add_argument("--out-json", default=None, help="Optional atomic output report JSON path")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model, ckpt_meta = load_model_from_checkpoint(args.checkpoint, device=device, use_raw_weights=args.use_raw_weights)
    shard_files, val_metas = scan_corpus_metadata(args.shards_dir, folds={args.val_fold}, max_samples=args.max_val_samples)

    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model.cfg.k_neighbors,
        num_rbf=model.cfg.num_rbf,
        max_rel_pos=model.cfg.max_rel_pos,
    )
    report = evaluate_three_regimes(
        model=model,
        shard_dir=args.shards_dir,
        shard_files=shard_files,
        val_metas=val_metas,
        device=device,
        graph_cfg=graph_cfg,
        eval_max_tokens=args.eval_max_tokens,
        max_batch_size=args.max_batch_size,
        num_workers=args.num_workers,
        use_bf16=(args.amp == "bf16"),
    )
    report["checkpoint"] = str(args.checkpoint)
    report["checkpoint_meta"] = ckpt_meta
    report["val_fold"] = args.val_fold
    report["device"] = str(device)
    if args.bench_latency:
        report["latency_bench"] = benchmark_single_chain_latency(model, device=device, seq_len=256, iters=5)

    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".tmp_{out_p.name}.{os.getpid()}")
        try:
            with open(tmp_p, "wb") as fh:
                fh.write((json.dumps(report, indent=2) + "\n").encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_p, out_p)
        except BaseException:
            tmp_p.unlink(missing_ok=True)
            raise
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _cli()
