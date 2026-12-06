# SPDX-License-Identifier: AGPL-3.0-or-later
"""GPU/CPU trainer for `PVVEP02-Phase1` Factorized Residual Dual-Tower Potts GNN.

Implements:
- Dual-graph batch collator (`G_3d` + one `G_evo` per protein) with column-mask-invariant
  active-tier `N_eff` & `active_shell_log1p_neff` (`INV-DT-ISOLATION-2`)
- Per-sample bimodal routing (100% `has_3d` -> `Struct3dTower`; 100% `has_msa` -> `EvoTower`
  with Arm 1 `0.5*L_msa_direct + 0.5*L_dual_fused` and Arm 2 `50/50` `DUAL_CROSSMODAL` /
  3D-free `MSA_ONLY` anchor)
- Sequential staged `.backward()` (`L_3d.backward()` freeing `Struct3dTower` activations before
  `EvoTower` forward/backward) capping peak VRAM to `~1x` single-tower (`INV-DT-RESOURCE-4`)
- Single-sync atomic two-tower finiteness guard & branchless empty sub-batch handling
- `--smoke-step` 1-batch VRAM/finite-grad pre-flight check
- Mandatory post-training authoritative `FULL_3_REGIME` `eval_best.json` finalization on
  `best.pt` EMA weights (`INV-DT-EVAL-FINALIZE-5`)
- Atomic checkpointing, config-verified `--resume`, and optional `--hf-checkpoint-repo` sync
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .constants import (
    AuxPresenceFlags,
    ModalityRegime,
    MsaSupervisionPolicy,
    NUM_AA_CHANNELS,
    NUM_CV_FOLDS,
    ResidueAuxBits,
    VepCorpusStratum,
)
from .evaluate import (
    EvalMode,
    MASKED_MSA_PROBE_PROB,
    MASKED_MSA_PROBE_SEED,
    _RegimeAccumulator,
    compute_auroc_numpy,
    shutdown_dataloader_workers,
)
from .features import (
    DualGraphConfig,
    EpochSampleIndex,
    LazyWorkerShardCache,
    ModalityDropoutConfig,
    SampleIndexMeta,
    StratumWeightsConfig,
    TokenBatchConfig,
    TokenBudgetBatchSampler,
    make_sample_rng,
    scan_corpus_metadata,
)
from .losses import LOSS_TERM_KEYS, VepLossBreakdown, VepLossWeights, compute_vep_losses
from .model import potts_conditional_logits
from .model_dual_tower import (
    DUAL_TOWER_MODEL_ARCH,
    DualTowerConfig,
    DualTowerFusionMode,
    DualTowerPottsModel,
    DualTowerSampleRecord,
    FUSION_MODE_CHOICES,
    TowerPottsOutputs,
    build_dual_tower_sample_numpy,
    clean_dual_tower_state_dict,
    collate_dual_tower_batch,
    count_dual_tower_parameters,
    dual_tower_conditional_logits,
)
from .train import (
    ModelEma,
    SELECT_METRIC_CHOICES,
    SelectMetric,
    SingleFlightHfSyncer,
    _atomic_write_bytes,
    atomic_save_checkpoint,
    atomic_write_metrics_jsonl,
    build_cosine_scheduler,
    build_optimizer,
    canonical_state_dict,
    capture_rng_state,
    compute_selection_metric,
    load_optimizer_state_dict_compat,
    load_validated_metrics_jsonl,
    prime_forkserver,
    restore_rng_state,
    seed_everything,
    sweep_orphan_temps,
    unwrap_model,
)

_KL_EPS: float = 1.0e-7

_STRATUM_NAMES: dict[int, str] = {
    int(VepCorpusStratum.PDB100): "pdb100",
    int(VepCorpusStratum.AFDB_SWISSPROT): "afdb_swissprot",
    int(VepCorpusStratum.MSA_ONLY): "msa_only",
}

EVO_LOSS_TERM_KEYS: tuple[str, ...] = (
    "total",
    "potts_wt_nll",
    "potts_homolog_nll",
    "deep_kl",
    "indel_bce",
    "h_l2",
    "j_l2",
)


# ---------------------------------------------------------------------------
# Picklable Lazy Dual-Tower Shard Dataset
# ---------------------------------------------------------------------------


class DualTowerShardDataset:
    """Picklable PyTorch Dataset emitting dual-graph `DualTowerSampleRecord`s."""

    def __init__(
        self,
        shard_dir: str | Path,
        shard_files: tuple[str, ...],
        metas: list[SampleIndexMeta],
        *,
        fusion_mode: DualTowerFusionMode,
        is_training: bool,
        forced_regime: ModalityRegime | None = None,
        graph_cfg: DualGraphConfig = DualGraphConfig(),
        dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
        base_seed: int = 42,
        eval_msa_col_mask_prob: float = 0.0,
    ) -> None:
        if not math.isfinite(eval_msa_col_mask_prob) or not (0.0 <= eval_msa_col_mask_prob < 1.0):
            raise ValueError(
                f"eval_msa_col_mask_prob must be finite in [0, 1), got {eval_msa_col_mask_prob!r}"
            )
        self.shard_dir = str(Path(shard_dir))
        self.shard_files = shard_files
        self.metas = metas
        self.fusion_mode = fusion_mode
        self.is_training = is_training
        self.forced_regime = forced_regime
        self.graph_cfg = graph_cfg
        self.dropout_cfg = dropout_cfg
        self.base_seed = int(base_seed)
        self.eval_msa_col_mask_prob = float(eval_msa_col_mask_prob)
        self.epoch = 0
        self._cache: LazyWorkerShardCache | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_cache(self) -> LazyWorkerShardCache:
        if self._cache is None:
            self._cache = LazyWorkerShardCache(self.shard_dir, self.shard_files)
        return self._cache

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = None
        return state

    def __len__(self) -> int:
        return len(self.metas)

    def __getitem__(self, item: int | EpochSampleIndex | tuple[int, ...]) -> DualTowerSampleRecord:
        if isinstance(item, EpochSampleIndex):
            idx = item.sample_idx
            epoch = item.epoch
            forced_regime = (
                ModalityRegime(item.forced_regime) if item.forced_regime is not None else self.forced_regime
            )
        elif isinstance(item, tuple):
            idx = int(item[0])
            epoch = int(item[1]) if len(item) >= 2 else self.epoch
            forced_regime = (
                ModalityRegime(int(item[2]))
                if (len(item) >= 3 and item[2] is not None)
                else self.forced_regime
            )
        else:
            idx = int(item)
            epoch = self.epoch
            forced_regime = self.forced_regime

        meta = self.metas[idx]
        shard = self._get_cache().get_shard(meta.shard_idx)
        sample = shard.sample(meta.record_idx)
        if self.is_training:
            rng: np.random.Generator | None = make_sample_rng(self.base_seed, epoch, idx)
        elif self.eval_msa_col_mask_prob > 0.0:
            rng = make_sample_rng(self.base_seed, 0, idx)
        else:
            rng = None
        return build_dual_tower_sample_numpy(
            sample,
            fusion_mode=self.fusion_mode,
            is_training=self.is_training,
            forced_regime=forced_regime,
            graph_cfg=self.graph_cfg,
            dropout_cfg=self.dropout_cfg,
            rng=rng,
            eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
        )


# ---------------------------------------------------------------------------
# Staged Dual-Tower Losses & Detached 3D Cache (`INV-DT-RESOURCE-4`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetachedStruct3dCache:
    """Lightweight detached `Struct3dTower` predictions kept across staged `.backward()`."""

    cond_wt: Tensor  # [B_3d, L, 20] fp32 detached
    cond_homologs: dict[int, Tensor]  # slot -> [B_3d, L, 20] fp32 detached
    indel_logits: Tensor  # [B_3d, L, 2] fp32 detached
    z_node: Tensor | None  # [B_3d, L, D] detached (Arm 2 only)


@dataclass(frozen=True)
class EvoLossBreakdown:
    """Differentiable `EvoTower` loss + detached scalar telemetry."""

    total: Tensor
    potts_wt_nll: Tensor
    potts_homolog_nll: Tensor
    deep_kl: Tensor
    indel_bce: Tensor
    h_l2: Tensor
    j_l2: Tensor

    def as_detached_tensor(self) -> Tensor:
        return torch.stack(
            [
                self.total.detach(),
                self.potts_wt_nll.detach(),
                self.potts_homolog_nll.detach(),
                self.deep_kl.detach(),
                self.indel_bce.detach(),
                self.h_l2.detach(),
                self.j_l2.detach(),
            ]
        ).to(torch.float32)

    def as_float_dict(self) -> dict[str, float]:
        vals = self.as_detached_tensor().cpu().tolist()
        return {k: float(v) for k, v in zip(EVO_LOSS_TERM_KEYS, vals)}


def _slice_batch_rows(batch: dict[str, Any], row_idx: Tensor, full_bsz: int) -> dict[str, Any]:
    """Slices tensor values along dim 0 without copying when `row_idx` covers the full batch."""
    if int(row_idx.numel()) == full_bsz and bool(
        torch.equal(row_idx, torch.arange(full_bsz, device=row_idx.device, dtype=row_idx.dtype))
    ):
        return batch
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.index_select(0, row_idx)
        else:
            out[k] = v
    return out


def compute_struct3d_loss_and_cache(
    out_3d: TowerPottsOutputs,
    batch_3d: dict[str, Any],
    loss_weights: VepLossWeights,
    *,
    active_homolog_slots: tuple[int, ...],
    keep_z_node: bool,
) -> tuple[VepLossBreakdown, DetachedStruct3dCache]:
    """Computes full `v1.2` Arm A 3D supervision via `compute_vep_losses` and caches
    lightweight detached 3D logits/indels (`~1-10 MiB`, never keeping `J_3d`) for Stage 2."""
    device = out_3d.h_i.device
    bsz_3d = int(out_3d.h_i.shape[0])
    canon_3d_regimes = torch.full((bsz_3d,), int(ModalityRegime.STRUCT_3D_ONLY), dtype=torch.long, device=device)

    vep_batch_3d = {
        "regimes": canon_3d_regimes,
        "res_mask": batch_3d["res_mask"],
        "nbr_idx": batch_3d["nbr_idx_3d"],
        "edge_mask": batch_3d["edge_mask_3d"],
        "rev_edge_slot": batch_3d["rev_edge_slot_3d"],
        "aa_u8": batch_3d["aa_u8"],
        "homolog_aa_u8": batch_3d["homolog_aa_u8"],
        "homolog_valid": batch_3d["homolog_valid"],
        "deep_aa_target": batch_3d["deep_aa_target"],
        "deep_msa_valid": batch_3d["deep_msa_valid"],
        "aux_flags": batch_3d["aux_flags"],
        "aux_site_flags": batch_3d["aux_site_flags"],
        "aux_cont": batch_3d["aux_cont"],
        "pvtopo_target": batch_3d["pvtopo_target"],
        "phylo_kingdom_rate": batch_3d["phylo_kingdom_rate"],
        "msa_col_masked": batch_3d["msa_col_masked"],
        "is_superres_tier": batch_3d["is_superres_tier"],
        "deep_t_jet": batch_3d["deep_t_jet"],
    }
    breakdown = compute_vep_losses(
        out_3d.as_vep_potts_outputs(),
        vep_batch_3d,
        loss_weights,
        active_homolog_slots=active_homolog_slots,
    )

    # Precompute lightweight detached 3D conditional logits so Stage 1's `J_3d` graph frees immediately.
    with torch.no_grad():
        h_det = out_3d.h_i.detach().to(torch.float32)
        j_det = out_3d.J_ij.detach().to(torch.float32)
        nbr_3d = batch_3d["nbr_idx_3d"]
        mask_3d = batch_3d["edge_mask_3d"]
        cond_wt = potts_conditional_logits(h_det, j_det, nbr_3d, mask_3d, batch_3d["aa_u8"])
        cond_homologs: dict[int, Tensor] = {}
        hom_aa = batch_3d["homolog_aa_u8"]
        for slot in active_homolog_slots:
            cond_homologs[slot] = potts_conditional_logits(h_det, j_det, nbr_3d, mask_3d, hom_aa[:, slot, :])
        cache = DetachedStruct3dCache(
            cond_wt=cond_wt,
            cond_homologs=cond_homologs,
            indel_logits=out_3d.indel_logits.detach().to(torch.float32),
            z_node=out_3d.z_node.detach() if keep_z_node else None,
        )
    return breakdown, cache


def _map_cached_3d_to_msa_rows(
    cached_3d: DetachedStruct3dCache | None,
    has_3d_full: Tensor,  # [B] bool on device
    idx_msa: Tensor,  # [B_msa] long on device
    active_homolog_slots: tuple[int, ...],
) -> DetachedStruct3dCache | None:
    """Aligns detached `Struct3dTower` rows to `idx_msa`, zero-filling unimodal MSA-only rows."""
    if cached_3d is None:
        return None
    has_3d_in_msa = has_3d_full.index_select(0, idx_msa)
    pos_3d_full = (has_3d_full.to(torch.long).cumsum(0) - 1).clamp_min(0)
    row_in_3d = torch.where(has_3d_in_msa, pos_3d_full.index_select(0, idx_msa), torch.zeros_like(idx_msa))
    mask_3d_f = has_3d_in_msa[:, None, None].to(torch.float32)

    cond_wt = cached_3d.cond_wt.index_select(0, row_in_3d) * mask_3d_f
    cond_homologs: dict[int, Tensor] = {}
    for slot in active_homolog_slots:
        src = cached_3d.cond_homologs.get(slot)
        if src is not None:
            cond_homologs[slot] = src.index_select(0, row_in_3d) * mask_3d_f
    indel_logits = cached_3d.indel_logits.index_select(0, row_in_3d) * mask_3d_f
    z_node: Tensor | None = None
    if cached_3d.z_node is not None:
        z_node = cached_3d.z_node.index_select(0, row_in_3d) * has_3d_in_msa[:, None, None].to(
            cached_3d.z_node.dtype
        )
    return DetachedStruct3dCache(
        cond_wt=cond_wt,
        cond_homologs=cond_homologs,
        indel_logits=indel_logits,
        z_node=z_node,
    )


def compute_evo_loss(
    out_evo: TowerPottsOutputs,
    gate: Tensor,  # [B_msa] fp32
    batch_msa: dict[str, Any],
    cached_3d_msa: DetachedStruct3dCache | None,
    loss_weights: VepLossWeights,
    *,
    active_homolog_slots: tuple[int, ...],
) -> EvoLossBreakdown:
    """Computes `L_evo = w_dir * L_msa_direct(E_evo) + w_fus * L_dual_fused(E_3d.detach() + g_p * E_evo)`
    strictly in fp32 under `loss_weights` (`NO_UNMASKED_FULL_COPY`, `tjet_loss_alpha`, L2)."""
    device = out_evo.h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h_evo = out_evo.h_i.to(torch.float32)
        j_evo = out_evo.J_ij.to(torch.float32)
        indel_evo = out_evo.indel_logits.to(torch.float32)
        g_p = gate.to(torch.float32)

        res_mask = batch_msa["res_mask"].to(device=device, dtype=torch.bool)
        nbr_evo = batch_msa["nbr_idx_evo"].to(device=device, dtype=torch.long)
        edge_evo = batch_msa["edge_mask_evo"].to(device=device, dtype=torch.bool)
        rev_evo = batch_msa["rev_edge_slot_evo"].to(device=device, dtype=torch.long)
        aa_u8 = batch_msa["aa_u8"].to(device=device, dtype=torch.long)
        aux_flags = batch_msa["aux_flags"].to(device=device, dtype=torch.long)
        aux_site_flags = batch_msa["aux_site_flags"].to(device=device, dtype=torch.long)
        aux_cont = batch_msa["aux_cont"].to(device=device, dtype=torch.float32)

        w_dir = batch_msa["evo_w_msa_direct"].to(device=device, dtype=torch.float32)  # [B_msa]
        w_fus_raw = batch_msa["evo_w_dual_fused"].to(device=device, dtype=torch.float32)  # [B_msa]
        has_fused = cached_3d_msa is not None
        w_fus = w_fus_raw if has_fused else torch.zeros_like(w_fus_raw)
        w_sum = (w_dir + w_fus).clamp_min(0.0)

        if loss_weights.msa_supervision_policy is MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY:
            msa_col_masked = batch_msa["msa_col_masked"].to(device=device, dtype=torch.bool)
            is_superres_tier = batch_msa["is_superres_tier"].to(device=device, dtype=torch.bool)
            msa_sup_mask: Tensor | None = is_superres_tier.unsqueeze(1) | msa_col_masked
        else:
            msa_sup_mask = None

        if loss_weights.tjet_loss_alpha > 0.0 and batch_msa.get("deep_t_jet") is not None:
            raw_tjet = batch_msa["deep_t_jet"].to(device=device, dtype=torch.float32)
            safe_tjet = torch.where(torch.isfinite(raw_tjet), raw_tjet, torch.zeros_like(raw_tjet)).clamp(0.0, 1.0)
            site_weight: Tensor | None = 1.0 + float(loss_weights.tjet_loss_alpha) * safe_tjet
        else:
            site_weight = None

        # 1. WT conditional logits (reused in Deep-MSA KL)
        wt_cond_dir = potts_conditional_logits(h_evo, j_evo, nbr_evo, edge_evo, aa_u8)
        wt_logp_dir = F.log_softmax(wt_cond_dir, dim=-1)
        if has_fused:
            assert cached_3d_msa is not None
            wt_cond_fus = cached_3d_msa.cond_wt + g_p[:, None, None] * wt_cond_dir
            wt_logp_fus = F.log_softmax(wt_cond_fus, dim=-1)
        else:
            wt_logp_fus = wt_logp_dir

        wt_valid = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
        safe_wt = torch.where(wt_valid, aa_u8, torch.zeros_like(aa_u8))
        wt_nll_dir = -torch.gather(wt_logp_dir, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
        wt_nll_fus = (
            -torch.gather(wt_logp_fus, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
            if has_fused
            else wt_nll_dir
        )
        wt_vf = wt_valid.to(torch.float32)
        wt_num = ((w_dir[:, None] * wt_nll_dir + w_fus[:, None] * wt_nll_fus) * wt_vf).sum()
        wt_den = (w_sum[:, None] * wt_vf).sum().clamp_min(1.0)
        potts_wt_nll = wt_num / wt_den

        # 2. Multi-homolog Potts pseudolikelihood
        homolog_aa = batch_msa["homolog_aa_u8"].to(device=device, dtype=torch.long)
        homolog_valid = batch_msa["homolog_valid"].to(device=device, dtype=torch.bool)
        hom_loss_sum = h_evo.sum() * 0.0
        hom_den_sum = h_evo.new_tensor(0.0)
        if loss_weights.w_potts_homolog > 0.0 and active_homolog_slots:
            for slot in active_homolog_slots:
                row_valid = homolog_valid[:, slot]
                h_seq = homolog_aa[:, slot, :]
                h_valid = res_mask & row_valid.unsqueeze(1) & (h_seq >= 0) & (h_seq < NUM_AA_CHANNELS)
                safe_h = torch.where(h_valid, h_seq, torch.zeros_like(h_seq))
                h_cond_dir = potts_conditional_logits(h_evo, j_evo, nbr_evo, edge_evo, h_seq)
                h_lp_dir = F.log_softmax(h_cond_dir, dim=-1)
                h_nll_dir = -torch.gather(h_lp_dir, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                if has_fused and cached_3d_msa is not None and slot in cached_3d_msa.cond_homologs:
                    h_cond_fus = cached_3d_msa.cond_homologs[slot] + g_p[:, None, None] * h_cond_dir
                    h_lp_fus = F.log_softmax(h_cond_fus, dim=-1)
                    h_nll_fus = -torch.gather(h_lp_fus, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                else:
                    h_nll_fus = h_nll_dir
                hf = h_valid.to(torch.float32)
                if site_weight is not None:
                    hf = hf * site_weight
                hom_loss_sum = hom_loss_sum + ((w_dir[:, None] * h_nll_dir + w_fus[:, None] * h_nll_fus) * hf).sum()
                hom_den_sum = hom_den_sum + (w_sum[:, None] * hf).sum()
        potts_homolog_nll = hom_loss_sum / hom_den_sum.clamp_min(1.0)

        # 3. Clade-balanced Deep-MSA KL (strictly masked/superres under NO_UNMASKED_FULL_COPY)
        deep_aa_raw = batch_msa["deep_aa_target"].to(device=device, dtype=torch.float32)
        deep_finite = torch.all(torch.isfinite(deep_aa_raw), dim=-1)
        deep_valid = batch_msa["deep_msa_valid"].to(device=device, dtype=torch.bool) & res_mask & deep_finite
        if msa_sup_mask is not None:
            deep_valid = deep_valid & msa_sup_mask
        if loss_weights.w_deep_kl > 0.0:
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa_raw.clamp(0.0, 1.0), torch.zeros_like(deep_aa_raw))
            log_q = torch.log(safe_q.clamp_min(_KL_EPS))
            kl_dir = torch.where(
                safe_q > 0.0, safe_q * (log_q - wt_logp_dir), torch.zeros_like(wt_logp_dir)
            ).sum(dim=-1)
            kl_fus = (
                torch.where(safe_q > 0.0, safe_q * (log_q - wt_logp_fus), torch.zeros_like(wt_logp_fus)).sum(dim=-1)
                if has_fused
                else kl_dir
            )
            dv_f = deep_valid.to(torch.float32)
            if site_weight is not None:
                dv_f = dv_f * site_weight
            deep_kl = ((w_dir[:, None] * kl_dir + w_fus[:, None] * kl_fus) * dv_f).sum() / (
                (w_sum[:, None] * dv_f).sum().clamp_min(1.0)
            )
        else:
            deep_kl = wt_cond_dir.sum() * 0.0

        # 4. Indel BCE (`indel_dual = indel_3d.detach() + g_p * indel_evo`, unweighted by t_jet)
        indel_raw = aux_cont[:, :, 2:4]
        indel_valid = (
            res_mask
            & ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
            & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
            & torch.all(torch.isfinite(indel_raw), dim=-1)
        )
        if msa_sup_mask is not None:
            indel_valid = indel_valid & msa_sup_mask
        if loss_weights.w_indel > 0.0:
            iv_m = indel_valid.unsqueeze(-1)
            safe_ind = torch.where(iv_m, indel_raw, torch.zeros_like(indel_raw)).clamp(0.0, 1.0)
            bce_dir = F.binary_cross_entropy_with_logits(indel_evo, safe_ind, reduction="none")
            if has_fused and cached_3d_msa is not None:
                indel_dual = cached_3d_msa.indel_logits + g_p[:, None, None] * indel_evo
                bce_fus = F.binary_cross_entropy_with_logits(indel_dual, safe_ind, reduction="none")
            else:
                bce_fus = bce_dir
            iv_f = iv_m.to(torch.float32)
            indel_num = ((w_dir[:, None, None] * bce_dir + w_fus[:, None, None] * bce_fus) * iv_f).sum()
            indel_den = ((w_sum[:, None, None] * iv_f).sum() * 2.0).clamp_min(1.0)
            indel_bce = indel_num / indel_den
        else:
            indel_bce = indel_evo.sum() * 0.0

        # 5. EvoTower Potts gauge L2 regularization
        if loss_weights.w_h_l2 > 0.0:
            res_f = res_mask.to(torch.float32)
            h_l2 = ((h_evo * h_evo) * res_f.unsqueeze(-1)).sum() / (
                res_f.sum() * float(NUM_AA_CHANNELS)
            ).clamp_min(1.0)
        else:
            h_l2 = h_evo.sum() * 0.0

        recip_evo = (rev_evo >= 0) & edge_evo
        if loss_weights.w_j_l2 > 0.0:
            recip_cnt = recip_evo.to(torch.float32).sum()
            j_l2 = (j_evo * j_evo).sum() / (recip_cnt * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)).clamp_min(1.0)
        else:
            j_l2 = j_evo.sum() * 0.0

        w_wt_msa = loss_weights.effective_w_potts_wt_with_msa()
        total = (
            w_wt_msa * potts_wt_nll
            + loss_weights.w_potts_homolog * potts_homolog_nll
            + loss_weights.w_deep_kl * deep_kl
            + loss_weights.w_indel * indel_bce
            + loss_weights.w_h_l2 * h_l2
            + loss_weights.w_j_l2 * j_l2
        )
        return EvoLossBreakdown(
            total=total,
            potts_wt_nll=potts_wt_nll,
            potts_homolog_nll=potts_homolog_nll,
            deep_kl=deep_kl,
            indel_bce=indel_bce,
            h_l2=h_l2,
            j_l2=j_l2,
        )


# ---------------------------------------------------------------------------
# Staged 1-Step Execution with Atomic Two-Tower Finiteness Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualTowerStepResult:
    step_finite: bool
    has_3d_step: bool
    has_msa_step: bool
    loss_3d_total: Tensor
    loss_evo_total: Tensor
    loss_3d_terms: Tensor  # [len(LOSS_TERM_KEYS)] fp32 detached
    loss_evo_terms: Tensor  # [len(EVO_LOSS_TERM_KEYS)] fp32 detached
    grad_norm_3d: Tensor
    grad_norm_evo: Tensor
    gate_mean: Tensor


def run_dual_tower_train_step(
    *,
    model: DualTowerPottsModel,
    batch_cpu: dict[str, Any],
    batch: dict[str, Any],
    loss_weights: VepLossWeights,
    grad_clip_norm: float,
    device: torch.device,
    amp_enabled: bool,
    use_aux: bool,
    optimizer: torch.optim.Optimizer,
    struct_params: tuple[nn.Parameter, ...],
    evo_and_gate_params: tuple[nn.Parameter, ...],
    ema: ModelEma | None = None,
    scheduler: Any = None,
    step_optimizer: bool = True,
    struct_forward_fn: Callable[..., TowerPottsOutputs] | None = None,
    evo_forward_fn: Callable[..., TowerPottsOutputs] | None = None,
) -> DualTowerStepResult:
    """Executes one sequential staged `.backward()` step (`Struct3dTower` -> `EvoTower`)
    with atomic two-tower finiteness gating and branchless empty sub-batch handling."""
    optimizer.zero_grad(set_to_none=True)

    bsz = int(batch_cpu["has_3d"].shape[0])
    idx_3d_cpu = torch.nonzero(batch_cpu["has_3d"], as_tuple=False).squeeze(-1)
    idx_msa_cpu = torch.nonzero(batch_cpu["has_msa"], as_tuple=False).squeeze(-1)
    has_3d_step = int(idx_3d_cpu.numel()) > 0
    has_msa_step = int(idx_msa_cpu.numel()) > 0

    keep_z_node = model.cfg.fusion_mode is DualTowerFusionMode.FACTORIZED_CROSSMODAL
    fn_struct = struct_forward_fn if struct_forward_fn is not None else model.struct_tower
    fn_evo = evo_forward_fn if evo_forward_fn is not None else model.evo_tower

    # ---- Stage 1: Struct3dTower forward + loss + immediate backward (frees 3D activation graph!) ----
    cached_3d: DetachedStruct3dCache | None = None
    if has_3d_step:
        idx_3d = idx_3d_cpu.to(device=device, non_blocking=True)
        batch_3d = _slice_batch_rows(batch, idx_3d, bsz)
        hom_valid_3d_cpu = batch_cpu["homolog_valid"].index_select(0, idx_3d_cpu)
        active_h_3d = tuple(
            s for s in range(int(hom_valid_3d_cpu.shape[1])) if bool(hom_valid_3d_cpu[:, s].any().item())
        )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out_3d = fn_struct(
                base_node_feat=batch_3d["base_node_feat"],
                coord_n_ca_c_o=batch_3d["coord_n_ca_c_o"],
                coord_mask=batch_3d["coord_mask"],
                nbr_idx_3d=batch_3d["nbr_idx_3d"],
                res_mask=batch_3d["res_mask"],
                edge_mask_3d=batch_3d["edge_mask_3d"],
                has_3d_edge_3d=batch_3d["has_3d_edge_3d"],
                rev_edge_slot_3d=batch_3d["rev_edge_slot_3d"],
                return_aux=use_aux,
            )
        loss_3d_bd, cached_3d = compute_struct3d_loss_and_cache(
            out_3d,
            batch_3d,
            loss_weights,
            active_homolog_slots=active_h_3d,
            keep_z_node=keep_z_node,
        )
        loss_3d_bd.total.backward()
        loss_3d_total = loss_3d_bd.total.detach().to(torch.float32)
        loss_3d_terms = loss_3d_bd.as_detached_tensor()
        del out_3d, loss_3d_bd
    else:
        loss_3d_total = torch.zeros((), device=device, dtype=torch.float32)
        loss_3d_terms = torch.zeros(len(LOSS_TERM_KEYS), device=device, dtype=torch.float32)

    # ---- Stage 2: EvoTower + NeffGate forward + loss + backward ----
    if has_msa_step:
        idx_msa = idx_msa_cpu.to(device=device, non_blocking=True)
        batch_msa = _slice_batch_rows(batch, idx_msa, bsz)
        hom_valid_msa_cpu = batch_cpu["homolog_valid"].index_select(0, idx_msa_cpu)
        active_h_msa = tuple(
            s for s in range(int(hom_valid_msa_cpu.shape[1])) if bool(hom_valid_msa_cpu[:, s].any().item())
        )
        cached_3d_msa = _map_cached_3d_to_msa_rows(
            cached_3d,
            batch["has_3d"],
            idx_msa,
            active_homolog_slots=active_h_msa,
        )
        z_3d_for_msa = cached_3d_msa.z_node if cached_3d_msa is not None else None
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out_evo = fn_evo(
                base_node_feat=batch_msa["base_node_feat"],
                coord_n_ca_c_o=batch_msa["coord_n_ca_c_o"],
                coord_mask=batch_msa["coord_mask"],
                nbr_idx_evo=batch_msa["nbr_idx_evo"],
                res_mask=batch_msa["res_mask"],
                edge_mask_evo=batch_msa["edge_mask_evo"],
                has_3d_edge_evo=batch_msa["has_3d_edge_evo"],
                rev_edge_slot_evo=batch_msa["rev_edge_slot_evo"],
                apc_mi_val_evo=batch_msa["apc_mi_val_evo"],
                is_3d_free=batch_msa["evo_is_3d_free"],
                z_3d=z_3d_for_msa,
            )
        gate = model.compute_gate(
            batch_msa["active_tier_neff"],
            batch_msa["active_shell_log1p_neff"],
            has_msa=batch_msa["has_msa"],
        )
        loss_evo_bd = compute_evo_loss(
            out_evo,
            gate,
            batch_msa,
            cached_3d_msa,
            loss_weights,
            active_homolog_slots=active_h_msa,
        )
        loss_evo_bd.total.backward()
        loss_evo_total = loss_evo_bd.total.detach().to(torch.float32)
        loss_evo_terms = loss_evo_bd.as_detached_tensor()
        gate_mean = gate.detach().mean().to(torch.float32)
        del out_evo, loss_evo_bd, cached_3d_msa
    else:
        loss_evo_total = torch.zeros((), device=device, dtype=torch.float32)
        loss_evo_terms = torch.zeros(len(EVO_LOSS_TERM_KEYS), device=device, dtype=torch.float32)
        gate_mean = torch.zeros((), device=device, dtype=torch.float32)

    del cached_3d

    # ---- Atomic All-or-Nothing Two-Tower Finiteness Guard (1 GPU sync) ----
    grad_norm_3d = (
        torch.nn.utils.clip_grad_norm_(struct_params, max_norm=grad_clip_norm)
        if has_3d_step and struct_params
        else torch.zeros((), device=device, dtype=torch.float32)
    )
    grad_norm_evo = (
        torch.nn.utils.clip_grad_norm_(evo_and_gate_params, max_norm=grad_clip_norm)
        if has_msa_step and evo_and_gate_params
        else torch.zeros((), device=device, dtype=torch.float32)
    )
    step_finite = bool(
        (
            torch.isfinite(loss_3d_total)
            & torch.isfinite(loss_evo_total)
            & torch.isfinite(grad_norm_3d)
            & torch.isfinite(grad_norm_evo)
        ).item()
    )

    if not step_finite:
        optimizer.zero_grad(set_to_none=True)
    elif step_optimizer:
        optimizer.step()
        if ema is not None:
            ema.update(model)
        if scheduler is not None:
            scheduler.step()

    return DualTowerStepResult(
        step_finite=step_finite,
        has_3d_step=has_3d_step,
        has_msa_step=has_msa_step,
        loss_3d_total=loss_3d_total,
        loss_evo_total=loss_evo_total,
        loss_3d_terms=loss_3d_terms,
        loss_evo_terms=loss_evo_terms,
        grad_norm_3d=grad_norm_3d.detach().to(torch.float32),
        grad_norm_evo=grad_norm_evo.detach().to(torch.float32),
        gate_mean=gate_mean,
    )


# ---------------------------------------------------------------------------
# Dual-Tower 3-Regime, Masked-MSA Probe & Fast Dual-Only Evaluators
# ---------------------------------------------------------------------------


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate_dual_tower_cohort_regime(
    model: DualTowerPottsModel,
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
    """Evaluates `DualTowerPottsModel` on a cohort under a fixed `ModalityRegime` (`<= 2048` uncropped)."""
    acc = _RegimeAccumulator()
    if not metas:
        return acc.finalize()

    owned_ds: DualTowerShardDataset | None = None
    if loader is None:
        owned_ds = DualTowerShardDataset(
            shard_dir=shard_dir,
            shard_files=shard_files,
            metas=metas,
            fusion_mode=model.cfg.fusion_mode,
            is_training=False,
            forced_regime=regime,
            graph_cfg=graph_cfg,
            dropout_cfg=ModalityDropoutConfig(),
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
        active_loader: DataLoader = DataLoader(
            owned_ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_dual_tower_batch,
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
    gate_vals: list[float] = []
    try:
        for batch_cpu in active_loader:
            batch = _move_batch(batch_cpu, device)
            amp_enabled = use_bf16 and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                eval_out = model.forward_eval(batch, regime=regime, return_aux=compute_aux_metrics)

            if regime is ModalityRegime.DUAL_3D_MSA:
                gate_vals.extend(eval_out.gate.detach().cpu().tolist())

            res_mask = batch["res_mask"]
            aa_u8 = batch["aa_u8"]
            aux_flags = batch["aux_flags"]
            aux_site_flags = batch["aux_site_flags"]
            aux_cont = batch["aux_cont"]
            indel_logits = eval_out.indel_logits.to(torch.float32)
            strata_cpu = batch_cpu["strata"].tolist()
            active_h_slots = [
                h_slot
                for h_slot in range(int(batch_cpu["homolog_valid"].shape[1]))
                if bool(batch_cpu["homolog_valid"][:, h_slot].any().item())
            ]

            acc.num_proteins += int(res_mask.shape[0])

            # WT conditional Potts NLL + native AA recovery
            wt_cond = dual_tower_conditional_logits(eval_out, batch, aa_u8)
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

            # Multi-homolog Potts NLL
            homolog_aa = batch["homolog_aa_u8"]
            homolog_valid = batch["homolog_valid"]
            if active_h_slots:
                hom_nll_acc = wt_cond.new_tensor(0.0)
                hom_cnt_acc = wt_cond.new_tensor(0.0)
                for h_slot in active_h_slots:
                    rv = homolog_valid[:, h_slot]
                    h_seq = homolog_aa[:, h_slot, :]
                    h_valid = res_mask & rv.unsqueeze(1) & (h_seq >= 0) & (h_seq < NUM_AA_CHANNELS)
                    safe_h = torch.where(h_valid, h_seq, torch.zeros_like(h_seq))
                    h_cond = dual_tower_conditional_logits(eval_out, batch, h_seq)
                    h_lp = F.log_softmax(h_cond, dim=-1)
                    h_nll = -torch.gather(h_lp, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
                    hf = h_valid.to(torch.float32)
                    hom_nll_acc = hom_nll_acc + (h_nll * hf).sum()
                    hom_cnt_acc = hom_cnt_acc + hf.sum()
                hn_v, hc_v = torch.stack([hom_nll_acc, hom_cnt_acc]).cpu().tolist()
                acc.hom_nll_sum += hn_v
                acc.hom_count += hc_v

            # Deep-MSA KL + Indel BCE
            deep_aa = batch["deep_aa_target"]
            deep_finite = torch.all(torch.isfinite(deep_aa), dim=-1)
            deep_valid = batch["deep_msa_valid"] & res_mask & deep_finite
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(_KL_EPS)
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

            if del_seen < auroc_cap and ib_c > 0.0:
                rem = auroc_cap - del_seen
                del_s = indel_logits[:, :, 0][indel_valid][:rem].detach().cpu().numpy()
                del_y = (safe_ind_tgt[:, :, 0][indel_valid][:rem] >= 0.10).detach().cpu().numpy()
                if del_s.size > 0:
                    acc.del_scores.append(del_s)
                    acc.del_labels.append(del_y)
                    del_seen += int(del_s.size)

            if compute_aux_metrics and eval_out.aux is not None:
                if iface_seen < auroc_cap:
                    m_iface = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOASSEMBLY_INTERFACE)) != 0).unsqueeze(1)
                    rem = auroc_cap - iface_seen
                    sc_if = eval_out.aux.interface_logits[m_iface][:rem].detach().cpu().numpy()
                    if sc_if.size > 0:
                        y_if = (
                            ((aux_site_flags & int(ResidueAuxBits.BIOASSEMBLY_INTERFACE)) != 0)[m_iface][:rem]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        acc.iface_scores.append(sc_if)
                        acc.iface_labels.append(y_if)
                        iface_seen += int(sc_if.size)
                if func_seen < auroc_cap:
                    m_sprot = res_mask & ((aux_flags & int(AuxPresenceFlags.SPROT_ACTIVE_SITE)) != 0).unsqueeze(1)
                    rem = auroc_cap - func_seen
                    sc_sp = eval_out.aux.func_site_logits[:, :, 2:4].max(dim=-1).values[m_sprot][:rem].detach().cpu().numpy()
                    if sc_sp.size > 0:
                        y_sp = (
                            ((aux_site_flags & int(ResidueAuxBits.SPROT_ACT_SITE | ResidueAuxBits.SPROT_BINDING)) != 0)[
                                m_sprot
                            ][:rem]
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        acc.func_scores.append(sc_sp)
                        acc.func_labels.append(y_sp)
                        func_seen += int(sc_sp.size)
    finally:
        if owned_ds is not None:
            owned_ds.close()
        if was_training:
            model.train()

    res = acc.finalize()
    if gate_vals:
        g_arr = np.asarray(gate_vals, dtype=np.float64)
        res["gate_mean"] = float(g_arr.mean())
        res["gate_min"] = float(g_arr.min())
        res["gate_max"] = float(g_arr.max())
    return res


@torch.no_grad()
def evaluate_dual_tower_masked_msa_probe(
    model: DualTowerPottsModel,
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
    """Isolated deterministically seeded `3d_plus_msa_masked25` probe for `DualTowerPottsModel`."""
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

    owned_ds = DualTowerShardDataset(
        shard_dir=shard_dir,
        shard_files=shard_files,
        metas=metas,
        fusion_mode=model.cfg.fusion_mode,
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
        collate_fn=collate_dual_tower_batch,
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
                eval_out = model.forward_eval(batch, regime=ModalityRegime.DUAL_3D_MSA, return_aux=False)

            res_mask = batch["res_mask"]
            aa_u8 = batch["aa_u8"]
            aux_flags = batch["aux_flags"]
            aux_site_flags = batch["aux_site_flags"]
            aux_cont = batch["aux_cont"]
            msa_col_masked = batch["msa_col_masked"].to(torch.bool)
            indel_logits = eval_out.indel_logits.to(torch.float32)

            num_proteins += int(res_mask.shape[0])

            wt_cond = dual_tower_conditional_logits(eval_out, batch, aa_u8)
            log_p = F.log_softmax(wt_cond, dim=-1)

            deep_aa = batch["deep_aa_target"]
            deep_finite = torch.all(torch.isfinite(deep_aa), dim=-1)
            deep_valid = batch["deep_msa_valid"] & res_mask & deep_finite & msa_col_masked
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa.clamp(0.0, 1.0), torch.zeros_like(deep_aa))
            q_c = safe_q.clamp_min(_KL_EPS)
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


def evaluate_dual_tower_three_regimes(
    model: DualTowerPottsModel,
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
    """Runs full 3-regime evaluation + `masked_msa_probe` + `monotonicity_gate`."""
    bimodal = [m for m in val_metas if m.has_3d and m.has_msa]
    msa_only_cohort = [m for m in val_metas if (not m.has_3d) and m.has_msa]
    orphan_3d_cohort = [m for m in val_metas if m.has_3d and (not m.has_msa)]

    if bimodal and num_workers > 0:
        bimodal_ds = DualTowerShardDataset(
            shard_dir=shard_dir,
            shard_files=shard_files,
            metas=bimodal,
            fusion_mode=model.cfg.fusion_mode,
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
            collate_fn=collate_dual_tower_batch,
            pin_memory=(device.type == "cuda"),
            persistent_workers=True,
            multiprocessing_context=multiprocessing_context,
        )
        try:
            bimodal_sampler.set_forced_regime(ModalityRegime.DUAL_3D_MSA)
            res_dual = evaluate_dual_tower_cohort_regime(
                model, shard_dir, shard_files, bimodal,
                regime=ModalityRegime.DUAL_3D_MSA, device=device, graph_cfg=graph_cfg,
                eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
                num_workers=num_workers, use_bf16=use_bf16,
                multiprocessing_context=multiprocessing_context, loader=bimodal_loader,
            )
            bimodal_sampler.set_forced_regime(ModalityRegime.STRUCT_3D_ONLY)
            res_3d = evaluate_dual_tower_cohort_regime(
                model, shard_dir, shard_files, bimodal,
                regime=ModalityRegime.STRUCT_3D_ONLY, device=device, graph_cfg=graph_cfg,
                eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
                num_workers=num_workers, use_bf16=use_bf16,
                multiprocessing_context=multiprocessing_context, loader=bimodal_loader,
            )
            bimodal_sampler.set_forced_regime(ModalityRegime.MSA_ONLY)
            res_msa = evaluate_dual_tower_cohort_regime(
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
        res_dual = evaluate_dual_tower_cohort_regime(
            model, shard_dir, shard_files, bimodal,
            regime=ModalityRegime.DUAL_3D_MSA, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
        res_3d = evaluate_dual_tower_cohort_regime(
            model, shard_dir, shard_files, bimodal,
            regime=ModalityRegime.STRUCT_3D_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
        res_msa = evaluate_dual_tower_cohort_regime(
            model, shard_dir, shard_files, bimodal,
            regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )

    unimodal: dict[str, Any] = {}
    if msa_only_cohort:
        unimodal["msa_only_native"] = evaluate_dual_tower_cohort_regime(
            model, shard_dir, shard_files, msa_only_cohort,
            regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )
    if orphan_3d_cohort:
        unimodal["orphan_3d_native"] = evaluate_dual_tower_cohort_regime(
            model, shard_dir, shard_files, orphan_3d_cohort,
            regime=ModalityRegime.STRUCT_3D_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )

    masked_probe = evaluate_dual_tower_masked_msa_probe(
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
        "model_arch": DUAL_TOWER_MODEL_ARCH,
        "fusion_mode": model.cfg.fusion_mode.value,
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


def evaluate_dual_tower_fast_dual_only(
    model: DualTowerPottsModel,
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
    """Fast off-epoch validation running bimodal `3D+MSA` only (identical `val_homolog_nll`)."""
    bimodal = [m for m in val_metas if m.has_3d and m.has_msa]
    msa_only_cohort = [m for m in val_metas if (not m.has_3d) and m.has_msa]
    orphan_3d_cohort = [m for m in val_metas if m.has_3d and (not m.has_msa)]

    res_dual = evaluate_dual_tower_cohort_regime(
        model, shard_dir, shard_files, bimodal,
        regime=ModalityRegime.DUAL_3D_MSA, device=device, graph_cfg=graph_cfg,
        eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
        num_workers=num_workers, use_bf16=use_bf16,
        multiprocessing_context=multiprocessing_context,
    )
    unimodal: dict[str, Any] = {}
    if not bimodal and msa_only_cohort:
        unimodal["msa_only_native"] = evaluate_dual_tower_cohort_regime(
            model, shard_dir, shard_files, msa_only_cohort,
            regime=ModalityRegime.MSA_ONLY, device=device, graph_cfg=graph_cfg,
            eval_max_tokens=eval_max_tokens, max_batch_size=max_batch_size,
            num_workers=num_workers, use_bf16=use_bf16,
            multiprocessing_context=multiprocessing_context,
        )

    dual_nll = float(res_dual["wt_nll"])
    return {
        "eval_mode": EvalMode.FAST_DUAL_ONLY.value,
        "model_arch": DUAL_TOWER_MODEL_ARCH,
        "fusion_mode": model.cfg.fusion_mode.value,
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


# ---------------------------------------------------------------------------
# Authoritative `eval_best.json` Verification & Finalization (`INV-DT-EVAL-FINALIZE-5`)
# ---------------------------------------------------------------------------


def _write_eval_best_json_atomic(path: Path, report: dict[str, Any]) -> None:
    content = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, content)


def is_authoritative_eval_best(eval_best_path: Path, best_ckpt_path: Path) -> bool:
    """Returns True iff `eval_best.json` is an authoritative `FULL_3_REGIME` report
    matching `best.pt`'s `(epoch, global_step)` with non-null bool `monotonicity_gate.passed`
    and a valid `masked_msa_probe` dict."""
    if not eval_best_path.is_file() or not best_ckpt_path.is_file():
        return False
    try:
        data = json.loads(eval_best_path.read_text(encoding="utf-8"))
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    if not isinstance(data, dict) or not isinstance(best_ckpt, dict):
        return False
    if data.get("eval_mode") != EvalMode.FULL_3_REGIME.value:
        return False
    gate = data.get("monotonicity_gate")
    if not isinstance(gate, dict) or not isinstance(gate.get("passed"), bool):
        return False
    if not isinstance(data.get("masked_msa_probe"), dict):
        return False
    meta = data.get("checkpoint_meta")
    if not isinstance(meta, dict):
        return False
    return (
        meta.get("epoch") == best_ckpt.get("epoch")
        and meta.get("global_step") == best_ckpt.get("global_step")
    )


def finalize_eval_best_json(
    *,
    out_dir: Path,
    model_cfg: DualTowerConfig,
    shard_dir: str | Path,
    shard_files: tuple[str, ...],
    val_metas: list[SampleIndexMeta],
    device: torch.device,
    graph_cfg: DualGraphConfig,
    eval_max_tokens: int,
    max_batch_size: int,
    num_workers: int,
    use_bf16: bool,
    multiprocessing_context: Any = None,
) -> dict[str, Any] | None:
    """Guarantees `eval_best.json` is an authoritative `FULL_3_REGIME` report evaluated
    strictly on `best.pt`'s EMA weights (`INV-DT-EVAL-FINALIZE-5`)."""
    best_ckpt_path = out_dir / "best.pt"
    eval_best_path = out_dir / "eval_best.json"
    if not best_ckpt_path.is_file():
        return None
    if is_authoritative_eval_best(eval_best_path, best_ckpt_path):
        return json.loads(eval_best_path.read_text(encoding="utf-8"))

    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    eval_model = DualTowerPottsModel(model_cfg).to(device)
    raw_sd = best_ckpt.get("ema_state_dict") or best_ckpt["model_state_dict"]
    eval_model.load_state_dict(clean_dual_tower_state_dict(raw_sd), strict=True)
    eval_model.eval()

    report = evaluate_dual_tower_three_regimes(
        model=eval_model,
        shard_dir=shard_dir,
        shard_files=shard_files,
        val_metas=val_metas,
        device=device,
        graph_cfg=graph_cfg,
        eval_max_tokens=eval_max_tokens,
        max_batch_size=max_batch_size,
        num_workers=num_workers,
        use_bf16=use_bf16,
        multiprocessing_context=multiprocessing_context,
    )
    report["checkpoint_meta"] = {
        "model_arch": DUAL_TOWER_MODEL_ARCH,
        "fusion_mode": model_cfg.fusion_mode.value,
        "epoch": best_ckpt.get("epoch"),
        "global_step": best_ckpt.get("global_step"),
        "weights_source": "ema" if best_ckpt.get("ema_state_dict") is not None else best_ckpt.get("weights_source", "raw"),
        "select_metric_name": best_ckpt.get("select_metric_name"),
        "best_val_metric": best_ckpt.get("best_val_metric", best_ckpt.get("best_val_nll")),
    }
    _write_eval_best_json_atomic(eval_best_path, report)
    del eval_model
    return report


# ---------------------------------------------------------------------------
# Typed Dual-Tower Training Config, Strict `--resume` & Main Training Loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualTowerTrainConfig:
    """Immutable dual-tower training configuration persisted inside checkpoints."""

    val_fold: int = 1
    epochs: int = 100
    lr: float = 1.0e-3
    lr_min: float = 2.0e-5
    warmup_steps: int = 500
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    amp: str = "bf16"
    compile_model: bool = False
    seed: int = 42
    num_workers: int = 8
    max_nonfinite_steps: int = 5
    eval_every: int = 5
    select_metric: str | SelectMetric = SelectMetric.HOMOLOG_NLL.value
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    batch: TokenBatchConfig = TokenBatchConfig()
    stratum_weights: StratumWeightsConfig = StratumWeightsConfig()
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(
        msa_col_mask_prob=0.25,
        shallow_shell_drop_prob=0.50,
    )
    loss_weights: VepLossWeights = VepLossWeights(
        w_potts_wt=1.0,
        w_potts_wt_with_msa=0.0,
        wt_label_smoothing=0.08,
        w_potts_homolog=1.0,
        w_deep_kl=1.0,
        w_indel=0.25,
        w_h_l2=1.0e-3,
        w_j_l2=2.0e-2,
        tjet_loss_alpha=1.0,
        msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
    )

    def __post_init__(self) -> None:
        if not (0 <= self.val_fold < NUM_CV_FOLDS):
            raise ValueError(f"val_fold must be in 0..{NUM_CV_FOLDS - 1}, got {self.val_fold}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.amp not in ("bf16", "none"):
            raise ValueError(f"amp must be 'bf16' or 'none', got {self.amp!r}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0.0, 1.0), got {self.ema_decay}")
        if self.lr_min <= 0.0 or self.lr_min > self.lr:
            raise ValueError(f"Invalid LR bounds lr={self.lr}, lr_min={self.lr_min}")
        if self.max_nonfinite_steps < 1:
            raise ValueError("max_nonfinite_steps must be >= 1")
        if self.eval_every < 1:
            raise ValueError(f"eval_every must be >= 1, got {self.eval_every}")
        metric_str = self.select_metric_str()
        if metric_str not in SELECT_METRIC_CHOICES:
            raise ValueError(f"select_metric must be one of {SELECT_METRIC_CHOICES}, got {self.select_metric!r}")

    def select_metric_str(self) -> str:
        return self.select_metric.value if isinstance(self.select_metric, SelectMetric) else str(self.select_metric)

    def to_dict(self) -> dict[str, Any]:
        return {
            "val_fold": self.val_fold,
            "epochs": self.epochs,
            "lr": self.lr,
            "lr_min": self.lr_min,
            "warmup_steps": self.warmup_steps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
            "ema_decay": self.ema_decay,
            "amp": self.amp,
            "compile_model": self.compile_model,
            "seed": self.seed,
            "num_workers": self.num_workers,
            "max_nonfinite_steps": self.max_nonfinite_steps,
            "eval_every": self.eval_every,
            "select_metric": self.select_metric_str(),
            "max_train_samples": self.max_train_samples,
            "max_val_samples": self.max_val_samples,
            "batch": asdict(self.batch),
            "stratum_weights": asdict(self.stratum_weights),
            "dropout_cfg": asdict(self.dropout_cfg),
            "loss_weights": self.loss_weights.to_dict(),
        }


def validate_dual_tower_resume_compat(
    ckpt: dict[str, Any],
    model_cfg: DualTowerConfig,
    train_cfg: DualTowerTrainConfig,
) -> None:
    """Strictly validates `--resume` checkpoint compatibility (`INV-DT-EVAL-FINALIZE-5`)."""
    saved_arch = ckpt.get("model_arch") or ckpt.get("model_config", {}).get("model_arch")
    if saved_arch != DUAL_TOWER_MODEL_ARCH:
        raise ValueError(
            f"--resume model_arch mismatch: checkpoint has {saved_arch!r}, expected {DUAL_TOWER_MODEL_ARCH!r}"
        )
    saved_m = ckpt.get("model_config", {})
    saved_mode = ckpt.get("fusion_mode") or saved_m.get("fusion_mode")
    if saved_mode != model_cfg.fusion_mode.value:
        raise ValueError(
            f"--resume fusion_mode mismatch: checkpoint has {saved_mode!r}, current has {model_cfg.fusion_mode.value!r}"
        )
    saved_tower = saved_m.get("tower_cfg", saved_m)
    for key in (
        "hidden_dim",
        "msg_dim",
        "ffn_dim",
        "j_head_hidden",
        "global_ctx_bottleneck",
        "num_layers",
        "k_neighbors",
        "num_rbf",
        "max_rel_pos",
    ):
        if int(saved_tower.get(key, -1)) != getattr(model_cfg.tower_cfg, key):
            raise ValueError(
                f"--resume config mismatch on tower_cfg.{key}: checkpoint has {saved_tower.get(key)}, "
                f"current has {getattr(model_cfg.tower_cfg, key)}"
            )
    saved_t = ckpt.get("train_config", {})
    if int(saved_t.get("val_fold", -1)) != train_cfg.val_fold:
        raise ValueError(
            f"--resume val_fold mismatch: checkpoint has {saved_t.get('val_fold')}, current has {train_cfg.val_fold}"
        )


def run_dual_tower_smoke_step(
    *,
    shards_dir: str | Path,
    model_cfg: DualTowerConfig,
    train_cfg: DualTowerTrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Runs a 1-batch pre-flight peak-VRAM & finite-grad verification step (no checkpoints written)."""
    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_folds = {f for f in range(NUM_CV_FOLDS) if f != train_cfg.val_fold}
    shard_files, train_metas = scan_corpus_metadata(
        shards_dir, folds=train_folds, max_samples=train_cfg.max_train_samples
    )
    if not train_metas:
        raise ValueError(f"No training records found in {shards_dir} for folds={sorted(train_folds)}")

    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model_cfg.k_neighbors,
        num_rbf=model_cfg.num_rbf,
        max_rel_pos=model_cfg.max_rel_pos,
    )
    train_ds = DualTowerShardDataset(
        shard_dir=shards_dir,
        shard_files=shard_files,
        metas=train_metas,
        fusion_mode=model_cfg.fusion_mode,
        is_training=True,
        graph_cfg=graph_cfg,
        dropout_cfg=train_cfg.dropout_cfg,
        base_seed=train_cfg.seed,
    )
    sampler = TokenBudgetBatchSampler(
        metas=train_metas,
        max_tokens=train_cfg.batch.max_tokens,
        max_batch_size=train_cfg.batch.max_batch_size,
        max_effective_len=train_cfg.dropout_cfg.max_train_crop_len,
        stratum_weights=train_cfg.stratum_weights,
        shuffle=True,
        seed=train_cfg.seed,
        bucket_jitter=train_cfg.batch.bucket_jitter,
        include_epoch=True,
    )
    sampler.set_epoch(1)
    batches = sampler.build_batches()
    if not batches:
        raise RuntimeError("Empty training sampler during --smoke-step")

    # Pick the highest padded-token batch so peak VRAM reflects worst-case memory pressure.
    def _padded_cost(idxs: list[int]) -> int:
        max_l = max(min(train_metas[i].seq_len, train_cfg.dropout_cfg.max_train_crop_len) for i in idxs)
        return len(idxs) * max_l

    peak_idxs = max(batches, key=_padded_cost)
    items = [train_ds[EpochSampleIndex(i, 1, None)] for i in peak_idxs]
    train_ds.close()
    batch_cpu = collate_dual_tower_batch(items)

    model = DualTowerPottsModel(model_cfg).to(device)
    model.train()
    optimizer = build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    amp_enabled = (train_cfg.amp == "bf16") and (device.type == "cuda")
    use_aux = train_cfg.loss_weights.any_aux_enabled()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    batch = _move_batch(batch_cpu, device)
    res = run_dual_tower_train_step(
        model=model,
        batch_cpu=batch_cpu,
        batch=batch,
        loss_weights=train_cfg.loss_weights,
        grad_clip_norm=train_cfg.grad_clip_norm,
        device=device,
        amp_enabled=amp_enabled,
        use_aux=use_aux,
        optimizer=optimizer,
        struct_params=model.struct_tower_parameters(),
        evo_and_gate_params=model.evo_and_gate_parameters(),
        ema=None,
        scheduler=None,
        step_optimizer=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
    else:
        peak_vram_gib = 0.0
    elapsed = time.perf_counter() - t0

    bsz_s = int(batch_cpu["res_mask"].shape[0])
    lmax_s = int(batch_cpu["res_mask"].shape[1])
    recommended_tokens = 12_288 if peak_vram_gib > 34.0 else train_cfg.batch.max_tokens
    summary = {
        "smoke_step": True,
        "model_arch": DUAL_TOWER_MODEL_ARCH,
        "fusion_mode": model_cfg.fusion_mode.value,
        "param_counts": count_dual_tower_parameters(model),
        "batch_size": bsz_s,
        "seq_len_max": lmax_s,
        "padded_tokens": bsz_s * lmax_s,
        "has_3d_count": int(batch_cpu["has_3d"].sum().item()),
        "has_msa_count": int(batch_cpu["has_msa"].sum().item()),
        "loss_3d": float(res.loss_3d_total.item()),
        "loss_evo": float(res.loss_evo_total.item()),
        "grad_norm_3d": float(res.grad_norm_3d.item()),
        "grad_norm_evo": float(res.grad_norm_evo.item()),
        "gate_mean": float(res.gate_mean.item()),
        "step_finite": res.step_finite,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "recommended_max_tokens": recommended_tokens,
        "elapsed_secs": round(elapsed, 3),
    }
    if not res.step_finite:
        raise RuntimeError(f"--smoke-step detected non-finite loss or gradient: {summary}")
    return summary


def train_dual_tower_model(
    *,
    shards_dir: str | Path,
    out_dir: str | Path,
    model_cfg: DualTowerConfig,
    train_cfg: DualTowerTrainConfig,
    device: torch.device,
    resume_path: str | Path | None = None,
    hf_checkpoint_repo: str | None = None,
    hf_subdir: str = "checkpoints",
) -> dict[str, Any]:
    """Runs crash-resumable staged dual-tower training with authoritative `eval_best.json` finalization."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sweep_orphan_temps(out_p)

    mp_ctx = prime_forkserver(train_cfg.num_workers)
    seed_everything(train_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_folds = {f for f in range(NUM_CV_FOLDS) if f != train_cfg.val_fold}
    shard_files, train_metas = scan_corpus_metadata(
        shards_dir, folds=train_folds, max_samples=train_cfg.max_train_samples
    )
    _, val_metas = scan_corpus_metadata(
        shards_dir, folds={train_cfg.val_fold}, max_samples=train_cfg.max_val_samples
    )
    if not train_metas:
        raise ValueError(f"No training records found in {shards_dir} for folds={sorted(train_folds)}")

    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model_cfg.k_neighbors,
        num_rbf=model_cfg.num_rbf,
        max_rel_pos=model_cfg.max_rel_pos,
    )
    train_ds = DualTowerShardDataset(
        shard_dir=shards_dir,
        shard_files=shard_files,
        metas=train_metas,
        fusion_mode=model_cfg.fusion_mode,
        is_training=True,
        forced_regime=None,
        graph_cfg=graph_cfg,
        dropout_cfg=train_cfg.dropout_cfg,
        base_seed=train_cfg.seed,
    )
    train_sampler = TokenBudgetBatchSampler(
        metas=train_metas,
        max_tokens=train_cfg.batch.max_tokens,
        max_batch_size=train_cfg.batch.max_batch_size,
        max_effective_len=train_cfg.dropout_cfg.max_train_crop_len,
        stratum_weights=train_cfg.stratum_weights,
        shuffle=True,
        seed=train_cfg.seed,
        bucket_jitter=train_cfg.batch.bucket_jitter,
        include_epoch=True,
    )

    model = DualTowerPottsModel(model_cfg).to(device)
    param_counts = count_dual_tower_parameters(model)
    ema = ModelEma(model, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0.0 else None

    struct_fwd: Callable[..., TowerPottsOutputs] | None = None
    evo_fwd: Callable[..., TowerPottsOutputs] | None = None
    if train_cfg.compile_model and hasattr(torch, "compile"):
        # Compile tower callables externally so `model` stays canonical for EMA & checkpointing.
        struct_fwd = torch.compile(model.struct_tower, dynamic=True)  # type: ignore[assignment]
        evo_fwd = torch.compile(model.evo_tower, dynamic=True)  # type: ignore[assignment]

    steps_per_epoch_est = max(len(train_sampler), 1)
    total_steps_est = steps_per_epoch_est * train_cfg.epochs
    optimizer = build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=train_cfg.warmup_steps,
        total_steps=total_steps_est,
        lr_min_ratio=train_cfg.lr_min / train_cfg.lr,
    )

    metrics_path = out_p / "metrics.jsonl"
    last_ckpt_path = out_p / "last.pt"
    best_ckpt_path = out_p / "best.pt"
    eval_best_path = out_p / "eval_best.json"

    start_epoch = 1
    global_step = 0
    best_val_metric = float("inf")
    metrics_rows: list[dict[str, Any]] = []

    if resume_path is not None:
        rp = Path(resume_path)
        ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        validate_dual_tower_resume_compat(ckpt, model_cfg, train_cfg)
        clean_sd = clean_dual_tower_state_dict(ckpt["model_state_dict"])
        unwrap_model(model).load_state_dict(clean_sd, strict=True)
        if ema is not None:
            if ckpt.get("ema_meta") is not None:
                ema.load_state_dict(ckpt["ema_meta"], device=device)
            elif ckpt.get("ema_state_dict") is not None:
                ema_sd = clean_dual_tower_state_dict(ckpt["ema_state_dict"])
                for name, sp in ema.shadow.items():
                    if name in ema_sd:
                        sp.copy_(ema_sd[name].to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(ckpt.get("global_step", 0)), 0)
            else:
                for name, param in unwrap_model(model).named_parameters():
                    sp = ema.shadow.get(name)
                    if sp is not None:
                        sp.copy_(param.detach().to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(ckpt.get("global_step", 0)), 0)
        if ckpt.get("optimizer_state_dict") is not None:
            load_optimizer_state_dict_compat(optimizer, ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        saved_select_metric = ckpt.get(
            "select_metric_name", ckpt.get("train_config", {}).get("select_metric", SelectMetric.HOMOLOG_NLL.value)
        )
        if saved_select_metric == train_cfg.select_metric_str():
            best_val_metric = float(ckpt.get("best_val_metric", ckpt.get("best_val_nll", float("inf"))))
        else:
            best_val_metric = float("inf")
        metrics_rows = [r for r in load_validated_metrics_jsonl(metrics_path) if int(r.get("epoch", 0)) < start_epoch]

    last_mono_epoch: int | None = None
    last_mono_passed: bool | None = None
    for prev_row in reversed(metrics_rows):
        gate = prev_row.get("eval", {}).get("monotonicity_gate", {})
        if gate.get("checked_this_epoch", True) and isinstance(gate.get("passed"), bool):
            last_mono_epoch = int(prev_row["epoch"])
            last_mono_passed = bool(gate["passed"])
            break

    hf_syncer = SingleFlightHfSyncer(hf_checkpoint_repo, out_p, subdir=hf_subdir)
    stop_requested = False

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_sigterm)

    amp_enabled = (train_cfg.amp == "bf16") and (device.type == "cuda")
    use_aux = train_cfg.loss_weights.any_aux_enabled()
    consecutive_nonfinite = 0
    last_eval: dict[str, Any] = {}
    final_eval_best: dict[str, Any] | None = None

    struct_params = model.struct_tower_parameters()
    evo_and_gate_params = model.evo_and_gate_parameters()

    train_loader: DataLoader | None = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=train_cfg.num_workers,
        collate_fn=collate_dual_tower_batch,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(train_cfg.num_workers > 0),
        multiprocessing_context=(mp_ctx if train_cfg.num_workers > 0 else None),
    )

    try:
        for epoch in range(start_epoch, train_cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)

            model.train()
            t_train0 = time.perf_counter()
            ep_3d_acc = torch.zeros(len(LOSS_TERM_KEYS), device=device, dtype=torch.float64)
            ep_evo_acc = torch.zeros(len(EVO_LOSS_TERM_KEYS), device=device, dtype=torch.float64)
            ep_gate_acc = torch.zeros((), device=device, dtype=torch.float64)
            ep_steps = 0
            ep_3d_steps = 0
            ep_evo_steps = 0
            ep_tokens = 0
            ep_skipped_nonfinite = 0

            for batch_cpu in train_loader:
                batch = _move_batch(batch_cpu, device)
                step_res = run_dual_tower_train_step(
                    model=model,
                    batch_cpu=batch_cpu,
                    batch=batch,
                    loss_weights=train_cfg.loss_weights,
                    grad_clip_norm=train_cfg.grad_clip_norm,
                    device=device,
                    amp_enabled=amp_enabled,
                    use_aux=use_aux,
                    optimizer=optimizer,
                    struct_params=struct_params,
                    evo_and_gate_params=evo_and_gate_params,
                    ema=ema,
                    scheduler=scheduler,
                    step_optimizer=True,
                    struct_forward_fn=struct_fwd,
                    evo_forward_fn=evo_fwd,
                )

                if not step_res.step_finite:
                    consecutive_nonfinite += 1
                    ep_skipped_nonfinite += 1
                    print(
                        f"[nonfinite] ep={epoch} step={global_step} consecutive={consecutive_nonfinite} "
                        f"loss_3d={float(step_res.loss_3d_total.item())} "
                        f"loss_evo={float(step_res.loss_evo_total.item())} "
                        f"gn3d={float(step_res.grad_norm_3d.item())} "
                        f"gnevo={float(step_res.grad_norm_evo.item())} "
                        f"accs={batch_cpu['accessions'][:4]}",
                        flush=True,
                    )
                    if consecutive_nonfinite >= train_cfg.max_nonfinite_steps:
                        raise RuntimeError(f"Aborted after {consecutive_nonfinite} consecutive non-finite steps")
                    continue

                consecutive_nonfinite = 0
                global_step += 1
                ep_steps += 1
                ep_tokens += int(batch_cpu["lengths"].sum().item())
                if step_res.has_3d_step:
                    ep_3d_steps += 1
                    ep_3d_acc.add_(step_res.loss_3d_terms.to(torch.float64))
                if step_res.has_msa_step:
                    ep_evo_steps += 1
                    ep_evo_acc.add_(step_res.loss_evo_terms.to(torch.float64))
                    ep_gate_acc.add_(step_res.gate_mean.to(torch.float64))

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_elapsed = time.perf_counter() - t_train0

            mean_3d_terms = {
                k: float(v) / max(ep_3d_steps, 1)
                for k, v in zip(LOSS_TERM_KEYS, ep_3d_acc.cpu().tolist())
            }
            mean_evo_terms = {
                k: float(v) / max(ep_evo_steps, 1)
                for k, v in zip(EVO_LOSS_TERM_KEYS, ep_evo_acc.cpu().tolist())
            }
            mean_gate = float(ep_gate_acc.cpu().item()) / max(ep_evo_steps, 1)
            ep_loss_mean = mean_3d_terms["total"] + mean_evo_terms["total"]

            eval_mode = (
                EvalMode.FULL_3_REGIME
                if (
                    train_cfg.eval_every <= 1
                    or epoch == 1
                    or epoch == train_cfg.epochs
                    or (epoch % train_cfg.eval_every) == 0
                )
                else EvalMode.FAST_DUAL_ONLY
            )
            t_eval0 = time.perf_counter()
            val_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
            with val_ctx:
                if eval_mode is EvalMode.FULL_3_REGIME:
                    last_eval = evaluate_dual_tower_three_regimes(
                        model=model,
                        shard_dir=shards_dir,
                        shard_files=shard_files,
                        val_metas=val_metas,
                        device=device,
                        graph_cfg=graph_cfg,
                        eval_max_tokens=train_cfg.batch.eval_max_tokens,
                        max_batch_size=train_cfg.batch.max_batch_size,
                        num_workers=train_cfg.num_workers,
                        use_bf16=amp_enabled,
                        multiprocessing_context=mp_ctx,
                    )
                    last_mono_epoch = epoch
                    last_mono_passed = bool(last_eval["monotonicity_gate"]["passed"])
                else:
                    last_eval = evaluate_dual_tower_fast_dual_only(
                        model=model,
                        shard_dir=shards_dir,
                        shard_files=shard_files,
                        val_metas=val_metas,
                        device=device,
                        graph_cfg=graph_cfg,
                        eval_max_tokens=train_cfg.batch.eval_max_tokens,
                        max_batch_size=train_cfg.batch.max_batch_size,
                        num_workers=train_cfg.num_workers,
                        use_bf16=amp_enabled,
                        multiprocessing_context=mp_ctx,
                        last_checked_epoch=last_mono_epoch,
                        last_checked_passed=last_mono_passed,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_elapsed = time.perf_counter() - t_eval0

            val_metric = compute_selection_metric(last_eval, train_cfg.select_metric)
            is_best = math.isfinite(val_metric) and val_metric < best_val_metric
            if is_best:
                best_val_metric = val_metric

            ep_elapsed = time.perf_counter() - t_ep0
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "model_arch": DUAL_TOWER_MODEL_ARCH,
                "fusion_mode": model_cfg.fusion_mode.value,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_steps": ep_steps,
                "train_3d_steps": ep_3d_steps,
                "train_evo_steps": ep_evo_steps,
                "train_tokens": ep_tokens,
                "skipped_nonfinite": ep_skipped_nonfinite,
                "train_loss": ep_loss_mean,
                "train_loss_3d": mean_3d_terms["total"],
                "train_loss_evo": mean_evo_terms["total"],
                "train_gate_mean": mean_gate,
                "train_terms_3d": mean_3d_terms,
                "train_terms_evo": mean_evo_terms,
                "select_metric_name": train_cfg.select_metric_str(),
                "val_metric_value": val_metric,
                "best_val_metric": best_val_metric,
                "is_best": is_best,
                "eval_mode": eval_mode.value,
                "eval": last_eval,
                "train_secs": round(train_elapsed, 3),
                "eval_secs": round(eval_elapsed, 3),
                "elapsed_secs": round(ep_elapsed, 3),
                "train_tokens_per_sec": round(ep_tokens / max(train_elapsed, 1.0e-6), 1),
                "tokens_per_sec": round(ep_tokens / max(ep_elapsed, 1.0e-6), 1),
            }
            metrics_rows.append(row)

            raw_sd_cpu = {k: v.detach().cpu() for k, v in canonical_state_dict(model).items()}
            ema_full_sd = ema.full_model_state_dict(model) if ema is not None else None
            weights_source = "ema" if ema is not None else "raw"

            last_payload: dict[str, Any] = {
                "model_arch": DUAL_TOWER_MODEL_ARCH,
                "fusion_mode": model_cfg.fusion_mode.value,
                "epoch": epoch,
                "global_step": global_step,
                "select_metric_name": train_cfg.select_metric_str(),
                "best_val_metric": best_val_metric,
                "best_val_nll": best_val_metric,
                "weights_source": weights_source,
                "model_config": model_cfg.to_dict(),
                "train_config": train_cfg.to_dict(),
                "param_counts": param_counts,
                "model_state_dict": raw_sd_cpu,
                "ema_state_dict": ema_full_sd,
                "ema_meta": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": capture_rng_state(),
            }
            atomic_save_checkpoint(last_ckpt_path, last_payload)

            if is_best:
                best_payload: dict[str, Any] = {
                    "model_arch": DUAL_TOWER_MODEL_ARCH,
                    "fusion_mode": model_cfg.fusion_mode.value,
                    "epoch": epoch,
                    "global_step": global_step,
                    "select_metric_name": train_cfg.select_metric_str(),
                    "best_val_metric": best_val_metric,
                    "best_val_nll": best_val_metric,
                    "weights_source": weights_source,
                    "model_config": model_cfg.to_dict(),
                    "train_config": train_cfg.to_dict(),
                    "param_counts": param_counts,
                    "model_state_dict": ema_full_sd if ema_full_sd is not None else raw_sd_cpu,
                    "ema_state_dict": ema_full_sd,
                    "eval": last_eval,
                }
                atomic_save_checkpoint(best_ckpt_path, best_payload)
                if eval_mode is EvalMode.FULL_3_REGIME:
                    best_eval_report = dict(last_eval)
                    best_eval_report["checkpoint_meta"] = {
                        "model_arch": DUAL_TOWER_MODEL_ARCH,
                        "fusion_mode": model_cfg.fusion_mode.value,
                        "epoch": epoch,
                        "global_step": global_step,
                        "weights_source": weights_source,
                        "select_metric_name": train_cfg.select_metric_str(),
                        "best_val_metric": best_val_metric,
                    }
                    _write_eval_best_json_atomic(eval_best_path, best_eval_report)

            atomic_write_metrics_jsonl(metrics_path, metrics_rows)
            hf_syncer.enqueue_epoch_snapshot(
                epoch,
                ("last.pt", "best.pt", "metrics.jsonl", "eval_best.json"),
            )

            if eval_mode is EvalMode.FULL_3_REGIME:
                mono_str = str(last_eval["monotonicity_gate"]["passed"])
                mode_tag = "full"
            else:
                mono_str = (
                    f"skip(last={last_mono_passed}@ep{last_mono_epoch})"
                    if last_mono_epoch is not None
                    else "skip"
                )
                mode_tag = "fast"

            print(
                f"[dt-{model_cfg.fusion_mode.value} ep {epoch}/{train_cfg.epochs}] step={global_step} "
                f"L3d={mean_3d_terms['total']:.4f} Levo={mean_evo_terms['total']:.4f} gate={mean_gate:.3f} "
                f"val_{train_cfg.select_metric_str()}={val_metric:.4f} best={best_val_metric:.4f} "
                f"eval_mode={mode_tag} mono={mono_str} "
                f"tok/s={row['tokens_per_sec']:.0f} (train={train_elapsed:.1f}s eval={eval_elapsed:.1f}s)",
                flush=True,
            )
            if stop_requested:
                print("[train_dual_tower] SIGTERM received; exiting cleanly after atomic epoch checkpoint.", flush=True)
                break

        # Mandatory post-training authoritative `FULL_3_REGIME` `eval_best.json` finalization
        # on `best.pt` EMA weights BEFORE final HF upload (`INV-DT-EVAL-FINALIZE-5`).
        if not stop_requested and best_ckpt_path.is_file():
            final_eval_best = finalize_eval_best_json(
                out_dir=out_p,
                model_cfg=model_cfg,
                shard_dir=shards_dir,
                shard_files=shard_files,
                val_metas=val_metas,
                device=device,
                graph_cfg=graph_cfg,
                eval_max_tokens=train_cfg.batch.eval_max_tokens,
                max_batch_size=train_cfg.batch.max_batch_size,
                num_workers=train_cfg.num_workers,
                use_bf16=amp_enabled,
                multiprocessing_context=mp_ctx,
            )
            if final_eval_best is not None:
                hf_syncer.enqueue_epoch_snapshot(
                    train_cfg.epochs,
                    ("last.pt", "best.pt", "metrics.jsonl", "eval_best.json"),
                )
    finally:
        shutdown_dataloader_workers(train_loader)
        train_ds.close()
        hf_syncer.flush_and_close(timeout_secs=120.0)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "out_dir": str(out_p),
        "model_arch": DUAL_TOWER_MODEL_ARCH,
        "fusion_mode": model_cfg.fusion_mode.value,
        "param_counts": param_counts,
        "epochs_completed": len(metrics_rows),
        "global_step": global_step,
        "select_metric_name": train_cfg.select_metric_str(),
        "best_val_metric": best_val_metric,
        "last_eval": last_eval,
        "eval_best_finalized": final_eval_best is not None,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train PVVEP02-Phase1 Factorized Residual Dual-Tower Potts GNN on PVVSHD01 shards."
    )
    parser.add_argument("--shards-dir", required=True, help="Directory containing shard_*.pvvshd and manifest.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoints, metrics.jsonl, and eval_best.json")
    parser.add_argument(
        "--fusion-mode",
        default=DualTowerFusionMode.FACTORIZED_PURE.value,
        choices=FUSION_MODE_CHOICES,
        help="Ablation arm: factorized_pure (Arm 1) | factorized_crossmodal (Arm 2)",
    )
    parser.add_argument("--val-fold", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--k-neighbors", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--neff-ramp-k", type=float, default=8.0)
    parser.add_argument("--gate-hidden-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=16_384)
    parser.add_argument("--eval-max-tokens", type=int, default=16_384)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument(
        "--select-metric",
        default=SelectMetric.HOMOLOG_NLL.value,
        choices=SELECT_METRIC_CHOICES,
        help="Best-checkpoint selection metric on fused 3d_plus_msa validation (default: homolog_nll)",
    )
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lr-min", type=float, default=2.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Path to last.pt to resume crash-atomically")
    parser.add_argument("--smoke-step", action="store_true", help="Run 1-batch VRAM/finite-grad pre-flight check and exit")
    parser.add_argument("--hf-checkpoint-repo", default=None)
    parser.add_argument("--hf-subdir", default="checkpoints")
    # Stratum weights
    parser.add_argument("--pdb100-weight", type=float, default=1.2)
    parser.add_argument("--afdb-weight", type=float, default=1.0)
    parser.add_argument("--msa-only-weight", type=float, default=1.0)
    # Augmentation knobs (v1.2 Arm A defaults)
    parser.add_argument("--msa-col-mask-prob", type=float, default=0.25)
    parser.add_argument("--msa-span-mask-frac", type=float, default=0.0)
    parser.add_argument("--shallow-shell-drop-prob", type=float, default=0.50)
    parser.add_argument("--edge-3d-drop-prob", type=float, default=0.0)
    parser.add_argument("--token-3di-drop-prob", type=float, default=0.0)
    parser.add_argument("--msa-depth-thin-prob", type=float, default=0.0)
    # Loss weights (v1.2 Arm A hardened defaults)
    parser.add_argument(
        "--msa-supervision-policy",
        default=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY.value,
        choices=tuple(p.value for p in MsaSupervisionPolicy),
    )
    parser.add_argument("--w-potts-wt", type=float, default=1.0)
    parser.add_argument("--w-potts-wt-with-msa", type=float, default=0.0)
    parser.add_argument("--wt-label-smoothing", type=float, default=0.08)
    parser.add_argument("--w-potts-homolog", type=float, default=1.0)
    parser.add_argument("--w-deep-kl", type=float, default=1.0)
    parser.add_argument("--w-indel", type=float, default=0.25)
    parser.add_argument("--w-h-l2", type=float, default=1.0e-3)
    parser.add_argument("--w-j-l2", type=float, default=2.0e-2)
    parser.add_argument("--tjet-loss-alpha", type=float, default=1.0)
    parser.add_argument("--w-aux-interface", type=float, default=0.10)
    parser.add_argument("--w-aux-func-sites", type=float, default=0.15)
    parser.add_argument("--w-aux-dynamics", type=float, default=0.10)
    parser.add_argument("--w-aux-pvtopo", type=float, default=0.10)
    parser.add_argument("--w-aux-phylo-rate", type=float, default=0.05)
    parser.add_argument("--disable-all-aux", action="store_true")
    return parser


def _cli() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    model_cfg = DualTowerConfig.for_hidden_dim(
        fusion_mode=DualTowerFusionMode(args.fusion_mode),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        k_neighbors=args.k_neighbors,
        dropout=args.dropout,
        neff_ramp_k=args.neff_ramp_k,
        gate_hidden_dim=args.gate_hidden_dim,
    )
    loss_weights = VepLossWeights(
        w_potts_wt=args.w_potts_wt,
        w_potts_wt_with_msa=args.w_potts_wt_with_msa,
        wt_label_smoothing=args.wt_label_smoothing,
        w_potts_homolog=args.w_potts_homolog,
        w_deep_kl=args.w_deep_kl,
        w_indel=args.w_indel,
        w_h_l2=args.w_h_l2,
        w_j_l2=args.w_j_l2,
        tjet_loss_alpha=args.tjet_loss_alpha,
        msa_supervision_policy=MsaSupervisionPolicy(args.msa_supervision_policy),
        w_aux_interface=0.0 if args.disable_all_aux else args.w_aux_interface,
        w_aux_func_sites=0.0 if args.disable_all_aux else args.w_aux_func_sites,
        w_aux_dynamics=0.0 if args.disable_all_aux else args.w_aux_dynamics,
        w_aux_pvtopo=0.0 if args.disable_all_aux else args.w_aux_pvtopo,
        w_aux_phylo_rate=0.0 if args.disable_all_aux else args.w_aux_phylo_rate,
    )
    train_cfg = DualTowerTrainConfig(
        val_fold=args.val_fold,
        epochs=args.epochs,
        lr=args.lr,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        ema_decay=args.ema_decay,
        amp=args.amp,
        compile_model=args.compile,
        seed=args.seed,
        num_workers=args.num_workers,
        eval_every=args.eval_every,
        select_metric=args.select_metric,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        batch=TokenBatchConfig(
            max_tokens=args.max_tokens,
            max_batch_size=args.max_batch_size,
            eval_max_tokens=args.eval_max_tokens,
        ),
        stratum_weights=StratumWeightsConfig(
            pdb100=args.pdb100_weight,
            afdb_swissprot=args.afdb_weight,
            msa_only=args.msa_only_weight,
        ),
        dropout_cfg=ModalityDropoutConfig(
            msa_col_mask_prob=args.msa_col_mask_prob,
            msa_span_mask_frac=args.msa_span_mask_frac,
            shallow_shell_drop_prob=args.shallow_shell_drop_prob,
            edge_3d_drop_prob=args.edge_3d_drop_prob,
            token_3di_drop_prob=args.token_3di_drop_prob,
            msa_depth_thin_prob=args.msa_depth_thin_prob,
        ),
        loss_weights=loss_weights,
    )

    if args.smoke_step:
        summary = run_dual_tower_smoke_step(
            shards_dir=args.shards_dir,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            device=device,
        )
    else:
        summary = train_dual_tower_model(
            shards_dir=args.shards_dir,
            out_dir=args.out_dir,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            device=device,
            resume_path=args.resume,
            hf_checkpoint_repo=args.hf_checkpoint_repo,
            hf_subdir=args.hf_subdir,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
