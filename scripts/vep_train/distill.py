# SPDX-License-Identifier: AGPL-3.0-or-later
"""Online ensemble-to-student knowledge distillation trainer for PVVEP01 (`RM-178`).

Distills a `1..=5` fold frozen EMA teacher ensemble (`VepPottsGnn`, typically `d=128`)
online into a single `K=1` flagship student (`d=160` = `13.01 MiB`, or configurable BLIS width)
with zero changes to `model.py` or the `PVVEP01` export format.

Key invariants:
- `INV-VEP-DISTILL-GAUGE-1`: Linear `fp32` teacher ensemble averaging preserves exact zero-sum
  site fields `h_i`, reciprocal-edge symmetry, and double-centered couplings `J_ij` (`< 1e-6`).
- `INV-VEP-DISTILL-IDENTITY-1`: Exact `fp32` branchless zero-sync distillation losses
  (`distill_h_mse`, `distill_j_mse`, `distill_cond_kl`, `distill_indel_kl` via entropy-subtracted
  Bernoulli KL) evaluate to `0.0` when student outputs equal teacher ensemble outputs.
- `INV-VEP-DISTILL-GRAPH-COMPAT-1`: Teachers may differ in width/depth from the student, but every
  teacher MUST match `(k_neighbors, num_rbf, max_rel_pos)` (validated fail-closed on CPU).
- `INV-VEP-DISTILL-STARTUP-ORDER-1`: Strict 3-stage startup — (1) CPU fail-closed teacher & resume
  validation, (2) pre-CUDA `prime_forkserver`, (3) device placement & `SingleFlightHfSyncer`.
- `INV-VEP-DISTILL-LIFETIME-1`: Frozen teacher ensemble runs to completion inside `@torch.no_grad()`
  with streaming 1x activation release BEFORE student forward allocates its autograd graph.
- Crash-atomic epoch commit writes `best.pt` BEFORE `last.pt` BEFORE `metrics.jsonl`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import contextlib
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import signal
import threading
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .constants import (
    AuxPresenceFlags,
    MsaSupervisionPolicy,
    NUM_AA_CHANNELS,
    NUM_CV_FOLDS,
    PVVEP_MAX_MEMBERS,
    ResidueAuxBits,
)
from .evaluate import (
    EvalMode,
    evaluate_fast_dual_only,
    evaluate_three_regimes,
    shutdown_dataloader_workers,
)
from .export_pvvep import load_checkpoint_weights_for_export
from .features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    StratumWeightsConfig,
    TokenBatchConfig,
    TokenBudgetBatchSampler,
    VepShardTorchDataset,
    collate_vep_batch,
    scan_corpus_metadata,
)
from .losses import VepLossWeights, compute_vep_losses
from .model import (
    VepModelConfig,
    VepPottsGnn,
    VepPottsOutputs,
    count_parameters,
    potts_conditional_logits,
)
from .train import (
    ModelEma,
    SingleFlightHfSyncer,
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

DISTILL_LOSS_TERM_KEYS: tuple[str, ...] = (
    "total",
    "distill_only",
    "distill_h_mse",
    "distill_j_mse",
    "distill_cond_kl",
    "distill_indel_kl",
    "anchor_total",
)


# ---------------------------------------------------------------------------
# Explicit Domain ADTs & Validated Immutable Configs
# ---------------------------------------------------------------------------


class CorpusMode(str, Enum):
    """Explicit corpus split mode distinguishing held-out CV validation from full-corpus distillation."""

    HELD_OUT_VAL = "held_out_val"
    ALL_FOLDS = "all_folds"


class DistillSelectMetric(str, Enum):
    """Lower-is-better `best.pt` selection criterion for distillation runs."""

    HOMOLOG_PLUS_KL = "homolog_plus_kl"
    HOMOLOG_NLL = "homolog_nll"
    COMPOSITE = "composite"
    DUAL_WT_NLL = "dual_wt_nll"
    DISTILL_LOSS = "distill_loss"


DISTILL_SELECT_METRIC_CHOICES: tuple[str, ...] = tuple(m.value for m in DistillSelectMetric)


def default_v11_anchor_loss_weights() -> VepLossWeights:
    """Default `v1.1` regime-aware ground-truth anchor weights with all 5 privileged aux heads."""
    return VepLossWeights(
        w_potts_wt=1.0,
        w_potts_wt_with_msa=0.25,
        w_potts_homolog=1.0,
        w_deep_kl=1.0,
        w_indel=0.25,
        w_j_l2=1.0e-2,
        w_aux_interface=0.10,
        w_aux_func_sites=0.15,
        w_aux_dynamics=0.10,
        w_aux_pvtopo=0.10,
        w_aux_phylo_rate=0.05,
    )


def default_distill_dropout_config(
    *,
    msa_col_mask_prob: float = 0.10,
    shallow_shell_drop_prob: float = 0.0,
) -> ModalityDropoutConfig:
    """Default distillation modality dropout (`0.35 / 0.25 / 0.40`, clean shell-0 inputs by default)."""
    return ModalityDropoutConfig(
        p_3d_only=0.35,
        p_msa_only=0.25,
        p_dual=0.40,
        msa_col_mask_prob=msa_col_mask_prob,
        shallow_shell_drop_prob=shallow_shell_drop_prob,
    )


@dataclass(frozen=True)
class VepDistillLossWeights:
    """Validated multipliers & temperature for exact `fp32` online Potts distillation."""

    w_distill_h: float = 1.0
    w_distill_j: float = 10.0
    w_distill_kl: float = 1.0
    distill_temp: float = 1.5
    homolog_kl_scale: float = 0.5
    w_distill_indel: float = 0.5
    w_anchor: float = 0.15

    def __post_init__(self) -> None:
        for k, v in asdict(self).items():
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"Distill weight {k} must be finite, got {v!r}")
            if k == "distill_temp":
                if v <= 0.0:
                    raise ValueError(f"distill_temp must be > 0.0, got {v!r}")
            elif v < 0.0:
                raise ValueError(f"Distill weight {k} must be >= 0.0, got {v!r}")
        if (
            self.w_distill_h == 0.0
            and self.w_distill_j == 0.0
            and self.w_distill_kl == 0.0
            and self.w_distill_indel == 0.0
            and self.w_anchor == 0.0
        ):
            raise ValueError("At least one distillation or anchor loss weight must be > 0.0")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class VepDistillConfig:
    """Immutable distillation training configuration persisted inside checkpoints."""

    corpus_mode: CorpusMode = CorpusMode.HELD_OUT_VAL
    val_fold: int = 1
    epochs: int = 30
    lr: float = 1.0e-3
    lr_min: float = 2.0e-5
    warmup_steps: int = 300
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    amp: str = "bf16"
    compile_model: bool = False
    seed: int = 42
    num_workers: int = 8
    max_nonfinite_steps: int = 5
    eval_every: int = 5
    select_metric: DistillSelectMetric = DistillSelectMetric.HOMOLOG_PLUS_KL
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    batch: TokenBatchConfig = TokenBatchConfig(max_tokens=16_384, max_batch_size=32, eval_max_tokens=24_576)
    stratum_weights: StratumWeightsConfig = StratumWeightsConfig()
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(msa_col_mask_prob=0.10, shallow_shell_drop_prob=0.0)
    distill_weights: VepDistillLossWeights = VepDistillLossWeights()
    anchor_loss_weights: VepLossWeights = default_v11_anchor_loss_weights()

    def __post_init__(self) -> None:
        if not isinstance(self.corpus_mode, CorpusMode):
            raise ValueError(f"corpus_mode must be a CorpusMode enum, got {self.corpus_mode!r}")
        if not isinstance(self.select_metric, DistillSelectMetric):
            raise ValueError(f"select_metric must be a DistillSelectMetric enum, got {self.select_metric!r}")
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
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus_mode": self.corpus_mode.value,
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
            "select_metric": self.select_metric.value,
            "max_train_samples": self.max_train_samples,
            "max_val_samples": self.max_val_samples,
            "batch": asdict(self.batch),
            "stratum_weights": asdict(self.stratum_weights),
            "dropout_cfg": asdict(self.dropout_cfg),
            "distill_weights": self.distill_weights.to_dict(),
            "anchor_loss_weights": self.anchor_loss_weights.to_dict(),
        }


@dataclass(frozen=True)
class TeacherProvenance:
    """Immutable provenance record persisted in checkpoints for fail-closed `--resume` checks."""

    checkpoint_name: str
    sha256_hex: str
    model_config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_name": self.checkpoint_name,
            "sha256_hex": self.sha256_hex,
            "model_config": dict(self.model_config),
        }


@dataclass(frozen=True)
class TeacherPottsTargets:
    """Exact `fp32` linear-mean teacher ensemble targets (`INV-VEP-DISTILL-GAUGE-1`)."""

    h_i: Tensor  # [B, L, 20] fp32 zero-sum
    J_ij: Tensor  # [B, L, K, 20, 20] fp32 reciprocal double-centered symmetric
    indel_logits: Tensor  # [B, L, 2] fp32


@dataclass(frozen=True)
class VepDistillLossBreakdown:
    """Total differentiable distillation loss + per-term scalar telemetry."""

    total: Tensor
    distill_only: Tensor
    distill_h_mse: Tensor
    distill_j_mse: Tensor
    distill_cond_kl: Tensor
    distill_indel_kl: Tensor
    anchor_total: Tensor

    def as_detached_tensor(self) -> Tensor:
        """Stacks all 7 detached fp32 loss scalars on-device in `DISTILL_LOSS_TERM_KEYS` order (zero host sync)."""
        return torch.stack(
            [
                self.total.detach(),
                self.distill_only.detach(),
                self.distill_h_mse.detach(),
                self.distill_j_mse.detach(),
                self.distill_cond_kl.detach(),
                self.distill_indel_kl.detach(),
                self.anchor_total.detach(),
            ]
        ).to(torch.float32)

    def as_float_dict(self) -> dict[str, float]:
        vals = self.as_detached_tensor().cpu().tolist()
        return {k: float(v) for k, v in zip(DISTILL_LOSS_TERM_KEYS, vals)}


# ---------------------------------------------------------------------------
# Frozen Teacher Ensemble Loading (Two-Stage Pre-CUDA) & Streaming Averaging
# ---------------------------------------------------------------------------


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_teacher_ensemble_cpu(
    teacher_paths: Sequence[str | Path],
    student_cfg: VepModelConfig,
) -> tuple[tuple[VepPottsGnn, ...], tuple[TeacherProvenance, ...]]:
    """Stage-1 fail-closed CPU validation & EMA loading of `1..=5` frozen teachers.

    Executes strictly on CPU before `prime_forkserver` and CUDA initialization
    (`INV-VEP-DISTILL-STARTUP-ORDER-1` & `INV-VEP-DISTILL-GRAPH-COMPAT-1`).
    """
    paths = [Path(p) for p in teacher_paths]
    if not (1 <= len(paths) <= PVVEP_MAX_MEMBERS):
        raise ValueError(f"Distillation requires 1..={PVVEP_MAX_MEMBERS} teacher checkpoints, got {len(paths)}")

    models: list[VepPottsGnn] = []
    provenances: list[TeacherProvenance] = []
    for idx, ckpt_path in enumerate(paths):
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Teacher checkpoint #{idx} not found: {ckpt_path}")
        digest = _sha256_file_stream(ckpt_path)
        t_cfg_dict, np_sd = load_checkpoint_weights_for_export(ckpt_path, use_raw_weights=False)
        t_cfg = VepModelConfig.from_dict(t_cfg_dict)

        for key in ("k_neighbors", "num_rbf", "max_rel_pos"):
            if getattr(t_cfg, key) != getattr(student_cfg, key):
                raise ValueError(
                    f"Teacher #{idx} ({ckpt_path.name}) incompatible on {key}: "
                    f"teacher has {getattr(t_cfg, key)}, student has {getattr(student_cfg, key)}"
                )

        for k_name, arr in np_sd.items():
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Teacher #{idx} ({ckpt_path.name}) weight '{k_name}' contains non-finite values")

        t_model = VepPottsGnn(t_cfg)
        missing, unexpected = t_model.load_state_dict(
            {k: torch.from_numpy(v.copy()) for k, v in np_sd.items()},
            strict=False,
        )
        non_aux_missing = [k for k in missing if not k.startswith("aux_")]
        if non_aux_missing or unexpected:
            raise ValueError(
                f"Teacher #{idx} ({ckpt_path.name}) weight mismatch: "
                f"missing={non_aux_missing}, unexpected={unexpected}"
            )

        t_model.eval()
        for param in t_model.parameters():
            param.requires_grad_(False)

        models.append(t_model)
        provenances.append(
            TeacherProvenance(
                checkpoint_name=ckpt_path.name,
                sha256_hex=digest,
                model_config=t_cfg.to_dict(),
            )
        )

    return tuple(models), tuple(provenances)


def prepare_teachers_on_device(
    cpu_teachers: Sequence[VepPottsGnn],
    device: torch.device,
    *,
    compile_model: bool = False,
) -> tuple[nn.Module, ...]:
    """Stage-3 placement of validated CPU teachers onto target `device`, frozen and optionally compiled."""
    prepared: list[nn.Module] = []
    for t_model in cpu_teachers:
        t_model.to(device)
        t_model.eval()
        for param in t_model.parameters():
            param.requires_grad_(False)
        mod: nn.Module = t_model
        if compile_model and hasattr(torch, "compile"):
            mod = torch.compile(mod, dynamic=True)  # type: ignore[assignment]
        prepared.append(mod)
    return tuple(prepared)


def load_frozen_teacher_ensemble(
    teacher_paths: Sequence[str | Path],
    student_cfg: VepModelConfig,
    *,
    device: torch.device,
    compile_model: bool = False,
) -> tuple[tuple[nn.Module, ...], tuple[TeacherProvenance, ...]]:
    """Convenience loader running CPU fail-closed validation followed by device placement."""
    cpu_teachers, provenances = load_frozen_teacher_ensemble_cpu(teacher_paths, student_cfg)
    teachers = prepare_teachers_on_device(cpu_teachers, device, compile_model=compile_model)
    return teachers, provenances


@torch.no_grad()
def compute_teacher_ensemble_targets(
    teachers: Sequence[nn.Module],
    batch: dict[str, Any],
    *,
    device: torch.device,
    amp_enabled: bool = False,
) -> TeacherPottsTargets:
    """Runs `1..=5` frozen teachers sequentially under `@torch.no_grad()`, streaming exact `fp32` means.

    Frees each teacher's intermediate outputs before invoking the next teacher so peak teacher
    activation VRAM stays at `1x` single-teacher forward regardless of ensemble size `K`.
    """
    num_teachers = len(teachers)
    if num_teachers < 1:
        raise ValueError("teachers sequence must be non-empty")

    sum_h: Tensor | None = None
    sum_j: Tensor | None = None
    sum_indel: Tensor | None = None

    for idx, teacher in enumerate(teachers):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = teacher(batch, return_aux=False)
        h32 = out.h_i.to(torch.float32)
        j32 = out.J_ij.to(torch.float32)
        ind32 = out.indel_logits.to(torch.float32)
        del out

        if idx == 0:
            if num_teachers == 1:
                return TeacherPottsTargets(h_i=h32, J_ij=j32, indel_logits=ind32)
            sum_h = h32.clone()
            sum_j = j32.clone()
            sum_indel = ind32.clone()
        else:
            assert sum_h is not None and sum_j is not None and sum_indel is not None
            sum_h.add_(h32)
            sum_j.add_(j32)
            sum_indel.add_(ind32)
        del h32, j32, ind32

    assert sum_h is not None and sum_j is not None and sum_indel is not None
    inv_k = 1.0 / float(num_teachers)
    sum_h.mul_(inv_k)
    sum_j.mul_(inv_k)
    sum_indel.mul_(inv_k)
    return TeacherPottsTargets(h_i=sum_h, J_ij=sum_j, indel_logits=sum_indel)


# ---------------------------------------------------------------------------
# Exact fp32 Zero-Sync Distillation Loss (`compute_distill_losses`)
# ---------------------------------------------------------------------------


def _zero_like_grad(ref: Tensor) -> Tensor:
    return ref.sum() * 0.0


def _masked_temp_kl_sum_and_cnt(
    tch_logits: Tensor,  # [B, L, 20] fp32
    stu_logits: Tensor,  # [B, L, 20] fp32
    mask: Tensor,  # [B, L] bool
    inv_temp: float,
) -> tuple[Tensor, Tensor]:
    """Branchless exact `fp32` `(kl_sum, valid_count)` for `KL(softmax(tch/T) || softmax(stu/T))`."""
    log_p_t = F.log_softmax(tch_logits * inv_temp, dim=-1)
    p_t = log_p_t.exp()
    log_p_s = F.log_softmax(stu_logits * inv_temp, dim=-1)
    kl_tok = torch.where(
        p_t > 0.0,
        p_t * (log_p_t - log_p_s),
        torch.zeros_like(log_p_s),
    ).sum(dim=-1)
    mf = mask.to(torch.float32)
    return (kl_tok * mf).sum(), mf.sum()


def compute_distill_losses(
    student_outputs: VepPottsOutputs,
    teacher_targets: TeacherPottsTargets,
    batch: dict[str, Any],
    distill_weights: VepDistillLossWeights,
    anchor_loss_weights: VepLossWeights | None = None,
    *,
    active_homolog_slots: tuple[int, ...] | None = None,
) -> VepDistillLossBreakdown:
    """Computes exact `fp32` branchless zero-sync distillation + optional ground-truth anchor loss.

    All four pure distillation terms are strictly non-negative and equal `0.0` when student
    outputs match `teacher_targets` (`INV-VEP-DISTILL-IDENTITY-1`).
    """
    device = student_outputs.h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        stu_h = student_outputs.h_i.to(torch.float32)
        stu_j = student_outputs.J_ij.to(torch.float32)
        stu_indel = student_outputs.indel_logits.to(torch.float32)

        tch_h = teacher_targets.h_i.detach().to(device=device, dtype=torch.float32)
        tch_j = teacher_targets.J_ij.detach().to(device=device, dtype=torch.float32)
        tch_indel = teacher_targets.indel_logits.detach().to(device=device, dtype=torch.float32)

        res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
        nbr_idx = batch["nbr_idx"].to(device=device, dtype=torch.long)
        edge_mask = batch["edge_mask"].to(device=device, dtype=torch.bool)
        rev_edge_slot = batch["rev_edge_slot"].to(device=device, dtype=torch.long)
        aa_u8 = batch["aa_u8"].to(device=device, dtype=torch.long)
        aux_flags = batch["aux_flags"].to(device=device, dtype=torch.long)
        aux_site_flags = batch["aux_site_flags"].to(device=device, dtype=torch.long)

        # 1. Site field MSE over valid residues
        res_f = res_mask.to(torch.float32)
        if distill_weights.w_distill_h > 0.0:
            diff_h = stu_h - tch_h
            distill_h_mse = ((diff_h * diff_h) * res_f.unsqueeze(-1)).sum() / (
                res_f.sum() * float(NUM_AA_CHANNELS)
            ).clamp_min(1.0)
        else:
            distill_h_mse = _zero_like_grad(stu_h)

        # 2. Pairwise coupling MSE strictly over valid reciprocal edges
        recip_mask = edge_mask & (rev_edge_slot >= 0)
        if distill_weights.w_distill_j > 0.0:
            recip_f = recip_mask.to(torch.float32)
            diff_j = stu_j - tch_j
            distill_j_mse = ((diff_j * diff_j) * recip_f[..., None, None]).sum() / (
                recip_f.sum() * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)
            ).clamp_min(1.0)
        else:
            distill_j_mse = _zero_like_grad(stu_j)

        # 3. Temperature-scaled conditional Potts logit KL (WT + optional homolog conditional KL)
        if distill_weights.w_distill_kl > 0.0:
            temp = float(distill_weights.distill_temp)
            inv_temp = 1.0 / temp
            t2 = temp * temp

            tch_wt_cond = potts_conditional_logits(tch_h, tch_j, nbr_idx, edge_mask, aa_u8)
            stu_wt_cond = potts_conditional_logits(stu_h, stu_j, nbr_idx, edge_mask, aa_u8)
            wt_kl_sum, wt_kl_cnt = _masked_temp_kl_sum_and_cnt(tch_wt_cond, stu_wt_cond, res_mask, inv_temp)
            wt_kl = t2 * (wt_kl_sum / wt_kl_cnt.clamp_min(1.0))

            hom_kl = _zero_like_grad(stu_h)
            if distill_weights.homolog_kl_scale > 0.0:
                homolog_aa = batch["homolog_aa_u8"].to(device=device, dtype=torch.long)
                homolog_valid = batch["homolog_valid"].to(device=device, dtype=torch.bool)
                slots = (
                    active_homolog_slots
                    if active_homolog_slots is not None
                    else tuple(range(int(homolog_aa.shape[1])))
                )
                hom_kl_sum = _zero_like_grad(stu_h)
                hom_cnt_sum = stu_h.new_tensor(0.0)
                for h_slot in slots:
                    row_valid = homolog_valid[:, h_slot]
                    h_seq = homolog_aa[:, h_slot, :]
                    h_mask = res_mask & row_valid.unsqueeze(1)
                    tch_h_cond = potts_conditional_logits(tch_h, tch_j, nbr_idx, edge_mask, h_seq)
                    stu_h_cond = potts_conditional_logits(stu_h, stu_j, nbr_idx, edge_mask, h_seq)
                    s_kl, s_cnt = _masked_temp_kl_sum_and_cnt(tch_h_cond, stu_h_cond, h_mask, inv_temp)
                    hom_kl_sum = hom_kl_sum + s_kl
                    hom_cnt_sum = hom_cnt_sum + s_cnt
                hom_kl = t2 * (hom_kl_sum / hom_cnt_sum.clamp_min(1.0))

            distill_cond_kl = wt_kl + distill_weights.homolog_kl_scale * hom_kl
        else:
            distill_cond_kl = _zero_like_grad(stu_h)

        # 4. Exact Bernoulli KL on native indel logits over valid MSA residues
        #    KL(sigma(z_t) || sigma(z_s)) has identical gradient to BCE(z_s, sigma(z_t))
        #    and exact 0.0 minimum when stu_indel == tch_indel.
        if distill_weights.w_distill_indel > 0.0:
            indel_valid = (
                res_mask
                & ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
                & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
            )
            p_t = torch.sigmoid(tch_indel)
            log_pt = F.logsigmoid(tch_indel)
            log_1m_pt = F.logsigmoid(-tch_indel)
            log_ps = F.logsigmoid(stu_indel)
            log_1m_ps = F.logsigmoid(-stu_indel)
            kl_indel = p_t * (log_pt - log_ps) + (1.0 - p_t) * (log_1m_pt - log_1m_ps)
            iv_f = indel_valid.unsqueeze(-1).to(torch.float32)
            distill_indel_kl = (kl_indel * iv_f).sum() / (iv_f.sum() * 2.0).clamp_min(1.0)
        else:
            distill_indel_kl = _zero_like_grad(stu_indel)

        # 5. Optional Ground-Truth Anchor (`v1.1` regime-aware loss + all 5 privileged aux heads)
        if distill_weights.w_anchor > 0.0:
            effective_anchor_w = anchor_loss_weights if anchor_loss_weights is not None else default_v11_anchor_loss_weights()
            anchor_bd = compute_vep_losses(
                student_outputs,
                batch,
                effective_anchor_w,
                active_homolog_slots=active_homolog_slots,
            )
            anchor_total = anchor_bd.total
        else:
            anchor_total = _zero_like_grad(stu_h)

        distill_only = (
            distill_weights.w_distill_h * distill_h_mse
            + distill_weights.w_distill_j * distill_j_mse
            + distill_weights.w_distill_kl * distill_cond_kl
            + distill_weights.w_distill_indel * distill_indel_kl
        )
        total = distill_only + distill_weights.w_anchor * anchor_total
        return VepDistillLossBreakdown(
            total=total,
            distill_only=distill_only,
            distill_h_mse=distill_h_mse,
            distill_j_mse=distill_j_mse,
            distill_cond_kl=distill_cond_kl,
            distill_indel_kl=distill_indel_kl,
            anchor_total=anchor_total,
        )


# ---------------------------------------------------------------------------
# Effective Selection Metric, Resume Compatibility & Main Distillation Loop
# ---------------------------------------------------------------------------


def resolve_effective_select_metric(
    distill_cfg: VepDistillConfig,
    *,
    has_val_samples: bool,
) -> DistillSelectMetric:
    """Resolves the effective `DistillSelectMetric` deterministically once at Stage 1 startup."""
    if distill_cfg.select_metric is DistillSelectMetric.DISTILL_LOSS:
        return DistillSelectMetric.DISTILL_LOSS
    if not has_val_samples:
        if distill_cfg.corpus_mode is CorpusMode.ALL_FOLDS:
            return DistillSelectMetric.DISTILL_LOSS
        raise ValueError(
            f"No validation records found for val_fold={distill_cfg.val_fold} under corpus_mode=held_out_val"
        )
    return distill_cfg.select_metric


def compute_distill_selection_metric(
    *,
    effective_metric: DistillSelectMetric,
    eval_report: dict[str, Any] | None,
    ep_steps: int,
    mean_distill_only: float,
) -> float:
    """Computes lower-is-better `best.pt` scalar with zero-step `DISTILL_LOSS` guard."""
    if effective_metric is DistillSelectMetric.DISTILL_LOSS:
        if ep_steps <= 0 or not math.isfinite(mean_distill_only):
            return float("inf")
        return float(mean_distill_only)
    if eval_report is None:
        return float("inf")
    return compute_selection_metric(eval_report, effective_metric.value)


def _validate_distill_resume_compat(
    ckpt: dict[str, Any],
    model_cfg: VepModelConfig,
    distill_cfg: VepDistillConfig,
    provenances: tuple[TeacherProvenance, ...],
) -> None:
    """Fail-closed CPU compatibility check across student dims, corpus mode, val_fold, and teachers."""
    saved_m = ckpt.get("model_config", {})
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
        if int(saved_m.get(key, -1)) != getattr(model_cfg, key):
            raise ValueError(
                f"--resume config mismatch on model_config.{key}: "
                f"checkpoint has {saved_m.get(key)}, current has {getattr(model_cfg, key)}"
            )

    saved_d = ckpt.get("distill_config")
    if not isinstance(saved_d, dict):
        raise ValueError("--resume checkpoint is not a distillation checkpoint (missing 'distill_config')")

    if str(saved_d.get("corpus_mode", "")) != distill_cfg.corpus_mode.value:
        raise ValueError(
            f"--resume corpus_mode mismatch: checkpoint has {saved_d.get('corpus_mode')!r}, "
            f"current has {distill_cfg.corpus_mode.value!r}"
        )
    if int(saved_d.get("val_fold", -1)) != distill_cfg.val_fold:
        raise ValueError(
            f"--resume val_fold mismatch: checkpoint has {saved_d.get('val_fold')}, "
            f"current has {distill_cfg.val_fold}"
        )

    saved_teachers = ckpt.get("teachers")
    if not isinstance(saved_teachers, list) or len(saved_teachers) != len(provenances):
        raise ValueError(
            f"--resume teacher count mismatch: checkpoint has "
            f"{len(saved_teachers) if isinstance(saved_teachers, list) else None}, current has {len(provenances)}"
        )
    for idx, (saved_t, cur_t) in enumerate(zip(saved_teachers, provenances)):
        if str(saved_t.get("sha256_hex", "")) != cur_t.sha256_hex:
            raise ValueError(
                f"--resume teacher #{idx} SHA-256 mismatch: checkpoint has {saved_t.get('sha256_hex')!r} "
                f"({saved_t.get('checkpoint_name')}), current has {cur_t.sha256_hex!r} ({cur_t.checkpoint_name})"
            )


def distill_vep_model(
    *,
    teacher_paths: Sequence[str | Path],
    shards_dir: str | Path,
    out_dir: str | Path,
    model_cfg: VepModelConfig,
    distill_cfg: VepDistillConfig,
    device: torch.device,
    resume_path: str | Path | None = None,
    hf_checkpoint_repo: str | None = None,
    hf_subdir: str = "checkpoints",
) -> dict[str, Any]:
    """Runs crash-resumable online ensemble-to-student distillation (`INV-VEP-DISTILL-*`)."""
    # ------------------------------------------------------------------
    # Stage 1 (Strict CPU Fail-Closed Validation BEFORE forkserver/CUDA)
    # ------------------------------------------------------------------
    cpu_teachers, teacher_provenances = load_frozen_teacher_ensemble_cpu(teacher_paths, model_cfg)

    if distill_cfg.corpus_mode is CorpusMode.ALL_FOLDS:
        train_folds = set(range(NUM_CV_FOLDS))
    else:
        train_folds = {f for f in range(NUM_CV_FOLDS) if f != distill_cfg.val_fold}

    shard_files, train_metas = scan_corpus_metadata(
        shards_dir, folds=train_folds, max_samples=distill_cfg.max_train_samples
    )
    _, val_metas = scan_corpus_metadata(
        shards_dir, folds={distill_cfg.val_fold}, max_samples=distill_cfg.max_val_samples
    )
    if not train_metas:
        raise ValueError(f"No training records found in {shards_dir} for folds={sorted(train_folds)}")

    effective_select_metric = resolve_effective_select_metric(
        distill_cfg,
        has_val_samples=bool(val_metas),
    )

    resume_ckpt: dict[str, Any] | None = None
    if resume_path is not None:
        rp = Path(resume_path)
        resume_ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        _validate_distill_resume_compat(resume_ckpt, model_cfg, distill_cfg, teacher_provenances)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    sweep_orphan_temps(out_p)

    # ------------------------------------------------------------------
    # Stage 2 (Pre-CUDA Forkserver Priming BEFORE CUDA init & HF thread)
    # ------------------------------------------------------------------
    mp_ctx = prime_forkserver(distill_cfg.num_workers)

    # ------------------------------------------------------------------
    # Stage 3 (Device Placement, Compile, State Restore & HF Sync)
    # ------------------------------------------------------------------
    seed_everything(distill_cfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    teachers = prepare_teachers_on_device(
        cpu_teachers,
        device=device,
        compile_model=distill_cfg.compile_model,
    )
    del cpu_teachers

    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model_cfg.k_neighbors,
        num_rbf=model_cfg.num_rbf,
        max_rel_pos=model_cfg.max_rel_pos,
    )
    train_ds = VepShardTorchDataset(
        shard_dir=shards_dir,
        shard_files=shard_files,
        metas=train_metas,
        is_training=True,
        forced_regime=None,
        graph_cfg=graph_cfg,
        dropout_cfg=distill_cfg.dropout_cfg,
        base_seed=distill_cfg.seed,
    )
    train_sampler = TokenBudgetBatchSampler(
        metas=train_metas,
        max_tokens=distill_cfg.batch.max_tokens,
        max_batch_size=distill_cfg.batch.max_batch_size,
        max_effective_len=distill_cfg.dropout_cfg.max_train_crop_len,
        stratum_weights=distill_cfg.stratum_weights,
        shuffle=True,
        seed=distill_cfg.seed,
        bucket_jitter=distill_cfg.batch.bucket_jitter,
        include_epoch=True,
    )

    student: nn.Module = VepPottsGnn(model_cfg).to(device)
    param_counts = count_parameters(student)
    ema = ModelEma(student, decay=distill_cfg.ema_decay) if distill_cfg.ema_decay > 0.0 else None

    if distill_cfg.compile_model and hasattr(torch, "compile"):
        student = torch.compile(student, dynamic=True)  # type: ignore[assignment]

    steps_per_epoch_est = max(len(train_sampler), 1)
    total_steps_est = steps_per_epoch_est * distill_cfg.epochs
    optimizer = build_optimizer(student, lr=distill_cfg.lr, weight_decay=distill_cfg.weight_decay)
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=distill_cfg.warmup_steps,
        total_steps=total_steps_est,
        lr_min_ratio=distill_cfg.lr_min / distill_cfg.lr,
    )

    metrics_path = out_p / "metrics.jsonl"
    last_ckpt_path = out_p / "last.pt"
    best_ckpt_path = out_p / "best.pt"

    start_epoch = 1
    global_step = 0
    best_val_nll = float("inf")
    metrics_rows: list[dict[str, Any]] = []

    if resume_ckpt is not None:
        clean_sd = {
            (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
            for k, v in resume_ckpt["model_state_dict"].items()
        }
        unwrap_model(student).load_state_dict(clean_sd, strict=True)
        if ema is not None:
            if resume_ckpt.get("ema_meta") is not None:
                ema.load_state_dict(resume_ckpt["ema_meta"], device=device)
            elif resume_ckpt.get("ema_state_dict") is not None:
                ema_sd = {
                    (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
                    for k, v in resume_ckpt["ema_state_dict"].items()
                }
                for name, sp in ema.shadow.items():
                    if name in ema_sd:
                        sp.copy_(ema_sd[name].to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(resume_ckpt.get("global_step", 0)), 0)
            else:
                for name, param in unwrap_model(student).named_parameters():
                    sp = ema.shadow.get(name)
                    if sp is not None:
                        sp.copy_(param.detach().to(dtype=torch.float32, device=device))
                ema.num_updates = max(int(resume_ckpt.get("global_step", 0)), 0)
        if resume_ckpt.get("optimizer_state_dict") is not None:
            load_optimizer_state_dict_compat(optimizer, resume_ckpt["optimizer_state_dict"])
        if resume_ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if resume_ckpt.get("rng_state") is not None:
            restore_rng_state(resume_ckpt["rng_state"])
        start_epoch = int(resume_ckpt["epoch"]) + 1
        global_step = int(resume_ckpt.get("global_step", 0))
        saved_select_metric = resume_ckpt.get(
            "select_metric_name",
            resume_ckpt.get("distill_config", {}).get("select_metric", DistillSelectMetric.HOMOLOG_PLUS_KL.value),
        )
        if saved_select_metric == effective_select_metric.value:
            best_val_nll = float(resume_ckpt.get("best_val_nll", float("inf")))
        else:
            best_val_nll = float("inf")
        metrics_rows = [r for r in load_validated_metrics_jsonl(metrics_path) if int(r.get("epoch", 0)) < start_epoch]
        del resume_ckpt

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

    amp_enabled = (distill_cfg.amp == "bf16") and (device.type == "cuda")
    use_aux = (distill_cfg.distill_weights.w_anchor > 0.0) and distill_cfg.anchor_loss_weights.any_aux_enabled()
    consecutive_nonfinite = 0
    last_eval: dict[str, Any] = {}
    trainable_params = tuple(p for p in unwrap_model(student).parameters() if p.requires_grad)
    teachers_meta = [p.to_dict() for p in teacher_provenances]
    distill_cfg_dict = distill_cfg.to_dict()
    eval_is_in_sample = distill_cfg.corpus_mode is CorpusMode.ALL_FOLDS

    train_loader: DataLoader | None = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=distill_cfg.num_workers,
        collate_fn=collate_vep_batch,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(distill_cfg.num_workers > 0),
        multiprocessing_context=(mp_ctx if distill_cfg.num_workers > 0 else None),
    )

    try:
        for epoch in range(start_epoch, distill_cfg.epochs + 1):
            t_ep0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)

            student.train()
            t_train0 = time.perf_counter()
            ep_terms_acc = torch.zeros(len(DISTILL_LOSS_TERM_KEYS), device=device, dtype=torch.float64)
            ep_steps = 0
            ep_tokens = 0
            ep_skipped_nonfinite = 0

            for batch_cpu in train_loader:
                active_h_slots = tuple(
                    h_slot
                    for h_slot in range(int(batch_cpu["homolog_valid"].shape[1]))
                    if bool(batch_cpu["homolog_valid"][:, h_slot].any().item())
                )
                batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch_cpu.items()
                }
                optimizer.zero_grad(set_to_none=True)

                # INV-VEP-DISTILL-LIFETIME-1: Frozen teacher ensemble completes & drops intermediate
                # activations BEFORE student forward allocates its autograd graph.
                teacher_targets = compute_teacher_ensemble_targets(
                    teachers,
                    batch,
                    device=device,
                    amp_enabled=amp_enabled,
                )

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    student_outputs = student(batch, return_aux=use_aux)

                breakdown = compute_distill_losses(
                    student_outputs,
                    teacher_targets,
                    batch,
                    distill_cfg.distill_weights,
                    distill_cfg.anchor_loss_weights,
                    active_homolog_slots=active_h_slots,
                )
                del teacher_targets, student_outputs

                breakdown.total.backward()

                # Single-sync fail-closed post-backward finiteness guard (`INV-VEP-DISTILL-SYNC-1`)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    max_norm=distill_cfg.grad_clip_norm,
                )
                step_finite = bool((torch.isfinite(breakdown.total) & torch.isfinite(grad_norm_t)).item())

                if not step_finite:
                    optimizer.zero_grad(set_to_none=True)
                    consecutive_nonfinite += 1
                    ep_skipped_nonfinite += 1
                    loss_finite = bool(torch.isfinite(breakdown.total).item())
                    grad_norm_val = float(grad_norm_t.detach().item())
                    tag = "distill-nonfinite-grad" if loss_finite else "distill-nonfinite-forward"
                    print(
                        f"[{tag}] ep={epoch} step={global_step} consecutive={consecutive_nonfinite} "
                        f"grad_norm={grad_norm_val} accs={batch_cpu['accessions'][:4]} "
                        f"lens={batch_cpu['lengths'][:4].tolist()} terms={breakdown.as_float_dict()}",
                        flush=True,
                    )
                    del breakdown
                    if consecutive_nonfinite >= distill_cfg.max_nonfinite_steps:
                        raise RuntimeError(f"Aborted after {consecutive_nonfinite} consecutive non-finite steps")
                    continue

                consecutive_nonfinite = 0
                optimizer.step()
                if ema is not None:
                    ema.update(student)
                scheduler.step()
                global_step += 1

                ep_steps += 1
                ep_tokens += int(batch_cpu["lengths"].sum().item())
                ep_terms_acc.add_(breakdown.as_detached_tensor().to(torch.float64))
                del breakdown

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_elapsed = time.perf_counter() - t_train0

            ep_terms_host = ep_terms_acc.cpu().tolist()
            mean_terms = {
                k: (float(v) / float(ep_steps) if ep_steps > 0 else float("nan"))
                for k, v in zip(DISTILL_LOSS_TERM_KEYS, ep_terms_host)
            }
            ep_loss_mean = mean_terms["total"]
            ep_distill_only_mean = mean_terms["distill_only"]

            # Authoritative EMA evaluation (full 3-regime on ep 1 / eval_every / final; fast bimodal off-epochs)
            t_eval0 = time.perf_counter()
            eval_mode_str = "skipped_no_val"
            if val_metas:
                eval_mode = (
                    EvalMode.FULL_3_REGIME
                    if (
                        distill_cfg.eval_every <= 1
                        or epoch == 1
                        or epoch == distill_cfg.epochs
                        or (epoch % distill_cfg.eval_every) == 0
                    )
                    else EvalMode.FAST_DUAL_ONLY
                )
                eval_mode_str = eval_mode.value
                val_ctx = ema.apply_to(student) if ema is not None else contextlib.nullcontext()
                with val_ctx:
                    if eval_mode is EvalMode.FULL_3_REGIME:
                        last_eval = evaluate_three_regimes(
                            model=student,
                            shard_dir=shards_dir,
                            shard_files=shard_files,
                            val_metas=val_metas,
                            device=device,
                            graph_cfg=graph_cfg,
                            eval_max_tokens=distill_cfg.batch.eval_max_tokens,
                            max_batch_size=distill_cfg.batch.max_batch_size,
                            num_workers=distill_cfg.num_workers,
                            use_bf16=amp_enabled,
                            multiprocessing_context=mp_ctx,
                        )
                        last_mono_epoch = epoch
                        last_mono_passed = bool(last_eval["monotonicity_gate"]["passed"])
                    else:
                        last_eval = evaluate_fast_dual_only(
                            model=student,
                            shard_dir=shards_dir,
                            shard_files=shard_files,
                            val_metas=val_metas,
                            device=device,
                            graph_cfg=graph_cfg,
                            eval_max_tokens=distill_cfg.batch.eval_max_tokens,
                            max_batch_size=distill_cfg.batch.max_batch_size,
                            num_workers=distill_cfg.num_workers,
                            use_bf16=amp_enabled,
                            multiprocessing_context=mp_ctx,
                            last_checked_epoch=last_mono_epoch,
                            last_checked_passed=last_mono_passed,
                        )
            else:
                last_eval = {}

            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_elapsed = time.perf_counter() - t_eval0

            val_metric = compute_distill_selection_metric(
                effective_metric=effective_select_metric,
                eval_report=(last_eval if val_metas else None),
                ep_steps=ep_steps,
                mean_distill_only=ep_distill_only_mean,
            )

            is_best = math.isfinite(val_metric) and val_metric < best_val_nll
            if is_best:
                best_val_nll = val_metric

            ep_elapsed = time.perf_counter() - t_ep0
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "corpus_mode": distill_cfg.corpus_mode.value,
                "eval_is_in_sample": eval_is_in_sample,
                "num_teachers": len(teachers),
                "train_steps": ep_steps,
                "train_tokens": ep_tokens,
                "skipped_nonfinite": ep_skipped_nonfinite,
                "train_loss": ep_loss_mean,
                "distill_loss": ep_distill_only_mean,
                "train_terms": mean_terms,
                "select_metric_name": effective_select_metric.value,
                "val_metric_value": val_metric,
                "val_metric_nll": val_metric,
                "best_val_nll": best_val_nll,
                "is_best": is_best,
                "eval_mode": eval_mode_str,
                "eval": last_eval,
                "train_secs": round(train_elapsed, 3),
                "eval_secs": round(eval_elapsed, 3),
                "elapsed_secs": round(ep_elapsed, 3),
                "train_tokens_per_sec": round(ep_tokens / max(train_elapsed, 1.0e-6), 1),
                "tokens_per_sec": round(ep_tokens / max(ep_elapsed, 1.0e-6), 1),
            }
            metrics_rows.append(row)

            # Strict crash-atomic commit ordering: best.pt BEFORE last.pt BEFORE metrics.jsonl
            raw_sd_cpu = {k: v.detach().cpu() for k, v in canonical_state_dict(student).items()}
            ema_full_sd = ema.full_model_state_dict(student) if ema is not None else None

            if is_best:
                best_payload: dict[str, Any] = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "select_metric_name": effective_select_metric.value,
                    "best_val_nll": best_val_nll,
                    "weights_source": "ema" if ema is not None else "raw",
                    "model_config": model_cfg.to_dict(),
                    "train_config": distill_cfg_dict,
                    "distill_config": distill_cfg_dict,
                    "teachers": teachers_meta,
                    "param_counts": param_counts,
                    "model_state_dict": ema_full_sd if ema_full_sd is not None else raw_sd_cpu,
                    "ema_state_dict": ema_full_sd,
                    "eval": last_eval,
                }
                atomic_save_checkpoint(best_ckpt_path, best_payload)

            last_payload: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "select_metric_name": effective_select_metric.value,
                "best_val_nll": best_val_nll,
                "weights_source": "ema" if ema is not None else "raw",
                "model_config": model_cfg.to_dict(),
                "train_config": distill_cfg_dict,
                "distill_config": distill_cfg_dict,
                "teachers": teachers_meta,
                "param_counts": param_counts,
                "model_state_dict": raw_sd_cpu,
                "ema_state_dict": ema_full_sd,
                "ema_meta": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": capture_rng_state(),
            }
            atomic_save_checkpoint(last_ckpt_path, last_payload)

            atomic_write_metrics_jsonl(metrics_path, metrics_rows)
            hf_syncer.enqueue_epoch_snapshot(epoch, ("best.pt", "last.pt", "metrics.jsonl"))

            if eval_mode_str == EvalMode.FULL_3_REGIME.value:
                mono_str = str(last_eval["monotonicity_gate"]["passed"])
                mode_tag = "full"
            elif eval_mode_str == EvalMode.FAST_DUAL_ONLY.value:
                mono_str = (
                    f"skip(last={last_mono_passed}@ep{last_mono_epoch})"
                    if last_mono_epoch is not None
                    else "skip"
                )
                mode_tag = "fast"
            else:
                mono_str = "none"
                mode_tag = "no_val"

            insample_tag = " [in-sample]" if eval_is_in_sample else ""
            print(
                f"[distill ep {epoch}/{distill_cfg.epochs}] step={global_step} "
                f"loss={ep_loss_mean:.4f} (h={mean_terms['distill_h_mse']:.4f} "
                f"j={mean_terms['distill_j_mse']:.5f} kl={mean_terms['distill_cond_kl']:.4f} "
                f"ind={mean_terms['distill_indel_kl']:.4f} anc={mean_terms['anchor_total']:.4f}) "
                f"{effective_select_metric.value}={val_metric:.4f} best={best_val_nll:.4f} "
                f"eval={mode_tag}{insample_tag} mono={mono_str} "
                f"tok/s={row['tokens_per_sec']:.0f} (train={train_elapsed:.1f}s eval={eval_elapsed:.1f}s)",
                flush=True,
            )
            if stop_requested:
                print("[distill] SIGTERM received; exiting cleanly after atomic epoch checkpoint.", flush=True)
                break
    finally:
        shutdown_dataloader_workers(train_loader)
        train_ds.close()
        hf_syncer.flush_and_close(timeout_secs=30.0)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)

    return {
        "out_dir": str(out_p),
        "corpus_mode": distill_cfg.corpus_mode.value,
        "num_teachers": len(teachers),
        "teachers": teachers_meta,
        "param_counts": param_counts,
        "epochs_completed": len(metrics_rows),
        "global_step": global_step,
        "select_metric_name": effective_select_metric.value,
        "best_val_nll": best_val_nll,
        "last_eval": last_eval,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Online ensemble-to-student distillation trainer for PVVEP01 (1..=5 teachers -> 1 flagship student)."
    )
    parser.add_argument(
        "--teachers",
        nargs="+",
        required=True,
        help="1..=5 teacher .pt checkpoints (authoritative EMA weights loaded frozen)",
    )
    parser.add_argument("--shards-dir", required=True, help="Directory containing shard_*.pvvshd and manifest.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for student checkpoints and metrics.jsonl")
    parser.add_argument("--val-fold", type=int, default=1, help="Validation / telemetry fold (default: 1)")
    parser.add_argument(
        "--train-all-folds",
        action="store_true",
        help="Train student on 100%% of all 5 folds while optionally logging in-sample --val-fold telemetry",
    )
    # Student architecture (default flagship d=160 = 13.01 MiB)
    parser.add_argument("--hidden-dim", type=int, default=160, help="Student hidden width d (multiple of 16; default: 160)")
    parser.add_argument("--num-layers", type=int, default=4, help="Student EdgeGatedMpnnLayer depth (default: 4)")
    parser.add_argument("--k-neighbors", type=int, default=32, help="Dual-graph degree k (must match teachers; default: 32)")
    parser.add_argument("--dropout", type=float, default=0.1)
    # Schedule & optimization
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=16_384, help="Strict padded B * L_max training token budget")
    parser.add_argument("--eval-max-tokens", type=int, default=24_576, help="Strict padded B * L_max eval token budget")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=5, help="Run full 5-pass 3-regime eval every N epochs (default: 5)")
    parser.add_argument(
        "--select-metric",
        default=DistillSelectMetric.HOMOLOG_PLUS_KL.value,
        choices=DISTILL_SELECT_METRIC_CHOICES,
        help="Best-checkpoint selection criterion (default: homolog_plus_kl)",
    )
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lr-min", type=float, default=2.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", default="bf16", choices=("bf16", "none"))
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(..., dynamic=True) on student & teachers")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for local CPU dry-runs")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap for local CPU dry-runs")
    parser.add_argument("--resume", default=None, help="Path to last.pt to resume crash-atomically")
    parser.add_argument("--hf-checkpoint-repo", default=None, help="Optional Hugging Face model repo for async sync")
    parser.add_argument("--hf-subdir", default="checkpoints")
    # Stratum weights & modality/MSA augmentation
    parser.add_argument("--pdb100-weight", type=float, default=1.2)
    parser.add_argument("--afdb-weight", type=float, default=1.0)
    parser.add_argument("--msa-only-weight", type=float, default=1.0)
    parser.add_argument("--msa-col-mask-prob", type=float, default=0.10, help="Per-column MSA mask prob (default: 0.10)")
    parser.add_argument(
        "--shallow-shell-drop-prob",
        type=float,
        default=0.0,
        help="Training-only shell-0 drop probability (default: 0.0 so teachers & student match clean inference inputs)",
    )
    # Distillation loss weights
    parser.add_argument("--w-distill-h", type=float, default=1.0)
    parser.add_argument("--w-distill-j", type=float, default=10.0)
    parser.add_argument("--w-distill-kl", type=float, default=1.0)
    parser.add_argument("--distill-temp", type=float, default=1.5)
    parser.add_argument("--homolog-kl-scale", type=float, default=0.5)
    parser.add_argument("--w-distill-indel", type=float, default=0.5)
    parser.add_argument("--w-anchor", type=float, default=0.15)
    # Ground-truth anchor loss weights & supervision policy
    parser.add_argument(
        "--msa-supervision-policy",
        default=MsaSupervisionPolicy.ALL_VALID_TOKENS.value,
        choices=tuple(p.value for p in MsaSupervisionPolicy),
        help="Supervision mask policy for ground-truth anchor deep-MSA KL and indel BCE (default: all_valid)",
    )
    parser.add_argument("--w-potts-wt", type=float, default=1.0)
    parser.add_argument("--w-potts-wt-with-msa", type=float, default=0.25)
    parser.add_argument("--wt-label-smoothing", type=float, default=0.0)
    parser.add_argument("--w-potts-homolog", type=float, default=1.0)
    parser.add_argument("--w-deep-kl", type=float, default=1.0)
    parser.add_argument("--w-indel", type=float, default=0.25)
    parser.add_argument("--w-h-l2", type=float, default=0.0)
    parser.add_argument("--w-j-l2", type=float, default=1.0e-2)
    parser.add_argument("--tjet-loss-alpha", type=float, default=0.0)
    parser.add_argument("--w-aux-interface", type=float, default=0.10)
    parser.add_argument("--w-aux-func-sites", type=float, default=0.15)
    parser.add_argument("--w-aux-dynamics", type=float, default=0.10)
    parser.add_argument("--w-aux-pvtopo", type=float, default=0.10)
    parser.add_argument("--w-aux-phylo-rate", type=float, default=0.05)
    parser.add_argument("--disable-all-aux", action="store_true", help="Zero all 5 privileged aux anchor head weights")
    return parser


def _cli() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    model_cfg = VepModelConfig.for_hidden_dim(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        k_neighbors=args.k_neighbors,
        dropout=args.dropout,
    )
    distill_weights = VepDistillLossWeights(
        w_distill_h=args.w_distill_h,
        w_distill_j=args.w_distill_j,
        w_distill_kl=args.w_distill_kl,
        distill_temp=args.distill_temp,
        homolog_kl_scale=args.homolog_kl_scale,
        w_distill_indel=args.w_distill_indel,
        w_anchor=args.w_anchor,
    )
    anchor_loss_weights = VepLossWeights(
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
    distill_cfg = VepDistillConfig(
        corpus_mode=CorpusMode.ALL_FOLDS if args.train_all_folds else CorpusMode.HELD_OUT_VAL,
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
        select_metric=DistillSelectMetric(args.select_metric),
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
        dropout_cfg=default_distill_dropout_config(
            msa_col_mask_prob=args.msa_col_mask_prob,
            shallow_shell_drop_prob=args.shallow_shell_drop_prob,
        ),
        distill_weights=distill_weights,
        anchor_loss_weights=anchor_loss_weights,
    )
    summary = distill_vep_model(
        teacher_paths=args.teachers,
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        model_cfg=model_cfg,
        distill_cfg=distill_cfg,
        device=device,
        resume_path=args.resume,
        hf_checkpoint_repo=args.hf_checkpoint_repo,
        hf_subdir=args.hf_subdir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _cli()
