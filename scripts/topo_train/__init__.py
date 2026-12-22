# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clean-room OSS PyTorch training & evaluation harness for PVTSHD01/02/03 & PVTOPO01/04 topology models."""

from __future__ import annotations

from typing import Any

from .constants import (
    BIOPHYS_1D_CHANNELS,
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_TIER_WEIGHTS,
    FEATURE_DIM,
    FEATURE_DIM_V1_BIOPHYS,
    FEATURE_DIM_V2,
    FEATURE_DIM_V2_BIOPHYS,
    FEATURE_DIM_V4,
    RAW_TOPO_RECORD_DTYPE,
    ArchKind,
    ClusterSourceKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    FeatureConfig,
    LabelSourceTier,
    LatentCrfState,
    LineageTax6,
    ModalityRegime,
    PresenceFlags,
    PvtopoArchId,
    SlabSourceKind,
    TopoProteinClass,
    TopoSuperstate,
    crc32c,
    neff_to_confidence,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AugmentConfig": (".augment", "AugmentConfig"),
    "compute_biophys_1d_features": (".biophys_1d", "compute_biophys_1d_features"),
    "CrfGrammar": (".crf", "CrfGrammar"),
    "PartialLabelCrf": (".crf", "PartialLabelCrf"),
    "crf_marginals_from_potentials": (".crf", "crf_marginals_from_potentials"),
    "crf_viterbi_from_potentials": (".crf", "crf_viterbi_from_potentials"),
    "build_model": (".models", "build_model"),
    "compute_model_flops_and_budget": (".models", "compute_model_flops_and_budget"),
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
    "BIOPHYS_1D_CHANNELS",
    "DEFAULT_FEATURE_CONFIG",
    "DEFAULT_TIER_WEIGHTS",
    "FEATURE_DIM",
    "FEATURE_DIM_V1_BIOPHYS",
    "FEATURE_DIM_V2",
    "FEATURE_DIM_V2_BIOPHYS",
    "FEATURE_DIM_V4",
    "RAW_TOPO_RECORD_DTYPE",
    "ArchKind",
    "AugmentConfig",
    "ClusterSourceKind",
    "CoarseTaxonomy",
    "ColFlags",
    "CrfGrammar",
    "CrfState",
    "EnsembleInferenceOutput",
    "FeatureConfig",
    "LabelSourceTier",
    "LatentCrfState",
    "LineageTax6",
    "MmapPvtopoModel",
    "ModalityRegime",
    "PartialLabelCrf",
    "PresenceFlags",
    "PvtopoArchId",
    "PvtopoHeader",
    "SlabSourceKind",
    "TopoProteinClass",
    "TopoSuperstate",
    "build_model",
    "compute_biophys_1d_features",
    "compute_model_flops_and_budget",
    "count_parameters",
    "crc32c",
    "crf_marginals_from_potentials",
    "crf_viterbi_from_potentials",
    "export_pvtopo_from_models",
    "neff_to_confidence",
    "numpy_infer_pvtopo",
]
