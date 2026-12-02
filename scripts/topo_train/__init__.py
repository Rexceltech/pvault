# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clean-room OSS PyTorch training & evaluation harness for PVTSHD01/PVTOPO01 topology models."""

from __future__ import annotations

from typing import Any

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
    PvtopoArchId,
    RAW_TOPO_RECORD_DTYPE,
    SlabSourceKind,
    TopoProteinClass,
    TopoSuperstate,
    crc32c,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CrfGrammar": (".crf", "CrfGrammar"),
    "PartialLabelCrf": (".crf", "PartialLabelCrf"),
    "crf_marginals_from_potentials": (".crf", "crf_marginals_from_potentials"),
    "crf_viterbi_from_potentials": (".crf", "crf_viterbi_from_potentials"),
    "build_model": (".models", "build_model"),
    "count_parameters": (".models", "count_parameters"),
    "EnsembleInferenceOutput": (".export_pvtopo", "EnsembleInferenceOutput"),
    "MmapPvtopoModel": (".export_pvtopo", "MmapPvtopoModel"),
    "PvtopoHeader": (".export_pvtopo", "PvtopoHeader"),
    "export_pvtopo_from_models": (".export_pvtopo", "export_pvtopo_from_models"),
    "numpy_infer_pvtopo": (".export_pvtopo", "numpy_infer_pvtopo"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        from importlib import import_module

        mod = import_module(spec[0], __name__)
        return getattr(mod, spec[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ArchKind",
    "ClusterSourceKind",
    "CoarseTaxonomy",
    "ColFlags",
    "CrfGrammar",
    "CrfState",
    "DEFAULT_TIER_WEIGHTS",
    "EnsembleInferenceOutput",
    "FEATURE_DIM",
    "LabelSourceTier",
    "MmapPvtopoModel",
    "ModalityRegime",
    "PartialLabelCrf",
    "PresenceFlags",
    "PvtopoArchId",
    "PvtopoHeader",
    "RAW_TOPO_RECORD_DTYPE",
    "SlabSourceKind",
    "TopoProteinClass",
    "TopoSuperstate",
    "build_model",
    "count_parameters",
    "crc32c",
    "crf_marginals_from_potentials",
    "crf_viterbi_from_potentials",
    "export_pvtopo_from_models",
    "numpy_infer_pvtopo",
]
