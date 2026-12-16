# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone `PVVEP08` (`v8.0`) dual-tower training, calibration, physics, and wire package.

This top-level package intentionally imports ZERO `torch` modules so CPU-only callers
(`constants`, `data.shards`, `data.graph`, `physics.*`, `calibration.option_a_bins`,
and `wire.{format,layout,numpy_infer}`) run with zero `libtorch` overhead.
"""

from __future__ import annotations

from typing import Final

from .constants import (
    EVO_V6_MODEL_ARCH,
    PVVEP08_MAGIC,
    PVVEP08_VERSION,
    STRUCT3D_V4_MODEL_ARCH,
    AmpDtype,
    CalibTargetMode,
    CellId48,
    EvalRegime,
    FoldId,
    FusionMode,
    IndelPhysicsMode,
    OptimizerKind,
    PottsTemp,
    SchedulerKind,
    SelectMetric,
    TowerKind,
)

__version__: Final[str] = "0.8.0"

__all__: Final[tuple[str, ...]] = (
    "EVO_V6_MODEL_ARCH",
    "PVVEP08_MAGIC",
    "PVVEP08_VERSION",
    "STRUCT3D_V4_MODEL_ARCH",
    "AmpDtype",
    "CalibTargetMode",
    "CellId48",
    "EvalRegime",
    "FoldId",
    "FusionMode",
    "IndelPhysicsMode",
    "OptimizerKind",
    "PottsTemp",
    "SchedulerKind",
    "SelectMetric",
    "TowerKind",
    "__version__",
)
