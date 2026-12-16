# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone `PVVEP08` training subpackage (strictly unsupervised, `0` aux heads)."""

from __future__ import annotations

from .loop import TokenBatchConfig, TrainConfig, evaluate_validation, run_smoke_step, train_model
from .losses import LOSS_TERM_KEYS, LossBreakdown, LossWeights, compute_evo_v6_losses, compute_struct3d_losses
from .optim import (
    ModelEma,
    MuonParamPartition,
    MuonWithAdamW,
    build_lr_scheduler,
    build_optimizer,
    partition_params_for_muon,
)

__all__ = [
    "LOSS_TERM_KEYS",
    "LossBreakdown",
    "LossWeights",
    "ModelEma",
    "MuonParamPartition",
    "MuonWithAdamW",
    "TokenBatchConfig",
    "TrainConfig",
    "build_lr_scheduler",
    "build_optimizer",
    "compute_evo_v6_losses",
    "compute_struct3d_losses",
    "evaluate_validation",
    "partition_params_for_muon",
    "run_smoke_step",
    "train_model",
]
