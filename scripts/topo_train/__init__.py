# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clean-room OSS PyTorch training & evaluation harness for PVTSHD01 topology models."""

from .constants import (
    ArchKind,
    ClusterSourceKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    DEFAULT_TIER_WEIGHTS,
    FEATURE_DIM,
    LabelSourceTier,
    ModalityRegime,
    PresenceFlags,
    RAW_TOPO_RECORD_DTYPE,
    SlabSourceKind,
    TopoProteinClass,
)
from .crf import CrfGrammar, PartialLabelCrf
from .models import build_model, count_parameters

__all__ = [
    "ArchKind",
    "ClusterSourceKind",
    "CoarseTaxonomy",
    "ColFlags",
    "CrfGrammar",
    "CrfState",
    "DEFAULT_TIER_WEIGHTS",
    "FEATURE_DIM",
    "LabelSourceTier",
    "ModalityRegime",
    "PartialLabelCrf",
    "PresenceFlags",
    "RAW_TOPO_RECORD_DTYPE",
    "SlabSourceKind",
    "TopoProteinClass",
    "build_model",
    "count_parameters",
]
