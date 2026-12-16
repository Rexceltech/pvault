# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone `PVVEP08` training subpackage (strictly unsupervised, `0` aux heads)."""

from __future__ import annotations

from .eval_loop import (
    MASKED_MSA_PROBE_PROB,
    MASKED_MSA_PROBE_SEED,
    compute_select_metric,
    default_select_metric_for_tower,
    evaluate_masked_msa_probe,
    evaluate_validation,
    validate_resume_compat,
)
from .loop import TokenBatchConfig, TrainConfig, run_smoke_step, train_model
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
    "MASKED_MSA_PROBE_PROB",
    "MASKED_MSA_PROBE_SEED",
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
    "compute_select_metric",
    "compute_struct3d_losses",
    "default_select_metric_for_tower",
    "evaluate_masked_msa_probe",
    "evaluate_validation",
    "partition_params_for_muon",
    "run_smoke_step",
    "train_model",
    "validate_resume_compat",
]
