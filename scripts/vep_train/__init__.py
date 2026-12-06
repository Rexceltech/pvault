# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy PVVSHD01 multimodal VEP training dataset, featurizer, verifier, and PVVEP01 exporter.

Top-level imports strictly avoid PyTorch so dataset loading, shard verification,
pure-NumPy feature extraction, and `MmapPvvepModel` / `numpy_infer_pvvep` run
with stdlib + numpy only.
"""

from __future__ import annotations

from typing import Any

from .constants import (
    AuxPresenceFlags,
    CofactorPocketBits,
    MAX_PARTNER_RESIDUES,
    ModalityRegime,
    MsaDepthTier,
    MsaSourceKind,
    MsaSupervisionPolicy,
    NO_OFFSET,
    NO_TIER_SLOT,
    PVVEP_ALIGN,
    PVVEP_HEADER_BYTES,
    PVVEP_MAGIC,
    PVVEP_MAX_MEMBERS,
    PVVEP_VERSION,
    PVVSHD_HEADER_BYTES,
    PVVSHD_MAGIC,
    PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_V2_MAGIC,
    PVVSHD_V2_NUM_SECTIONS,
    PVVSHD_V2_RECORD_BYTES,
    PVVSHD_V2_VERSION,
    PVVSHD_VERSION,
    RAW_VEP_RECORD_DTYPE,
    RAW_VEP_RECORD_V2_DTYPE,
    ResidueAuxBits,
    SECTION_NAMES_V2,
    StructureModality,
    UNMAPPED_CLUSTER_ID,
    VEP_BASE_NODE_DIM,
    VEP_NODE_IN_DIM,
    VepCorpusStratum,
    compute_vep_edge_in_dim,
    crc32c,
)
from .dataset import (
    ApcMiCsrView,
    PvvshdCorpus,
    PvvshdSampleView,
    PvvshdShard,
    PvvshdTorchDataset,
)
from .verify_shards import ShardVerificationSummary, verify_pvvshd_corpus

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MmapPvvepModel": (".export_pvvep", "MmapPvvepModel"),
    "PvvepHeader": (".export_pvvep", "PvvepHeader"),
    "PvvepMemberView": (".export_pvvep", "PvvepMemberView"),
    "blis_linear_numpy": (".export_pvvep", "blis_linear_numpy"),
    "compute_member_stride_bytes": (".export_pvvep", "compute_member_stride_bytes"),
    "export_pvvep_binary": (".export_pvvep", "export_pvvep_binary"),
    "numpy_infer_pvvep": (".export_pvvep", "numpy_infer_pvvep"),
    "numpy_multi_mutant_delta_e": (".export_pvvep", "numpy_multi_mutant_delta_e"),
    "numpy_single_mutant_delta_e": (".export_pvvep", "numpy_single_mutant_delta_e"),
    "pack_linear_blis_packed_weights": (".export_pvvep", "pack_linear_blis_packed_weights"),
    "CompactSampleRecord": (".features", "CompactSampleRecord"),
    "DualGraphConfig": (".features", "DualGraphConfig"),
    "EpochSampleIndex": (".features", "EpochSampleIndex"),
    "ModalityDropoutConfig": (".features", "ModalityDropoutConfig"),
    "SampleIndexMeta": (".features", "SampleIndexMeta"),
    "StratumWeightsConfig": (".features", "StratumWeightsConfig"),
    "TokenBatchConfig": (".features", "TokenBatchConfig"),
    "TokenBudgetBatchSampler": (".features", "TokenBudgetBatchSampler"),
    "build_compact_sample_numpy": (".features", "build_compact_sample_numpy"),
    "build_dual_graph_numpy": (".features", "build_dual_graph_numpy"),
    "compute_geom_features_numpy": (".features", "compute_geom_features_numpy"),
    "compute_reciprocal_edge_slots": (".features", "compute_reciprocal_edge_slots"),
    "make_sample_rng": (".features", "make_sample_rng"),
    "scan_corpus_metadata": (".features", "scan_corpus_metadata"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_rel, attr = target
    import importlib

    mod = importlib.import_module(mod_rel, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


__all__ = [
    "ApcMiCsrView",
    "AuxPresenceFlags",
    "CofactorPocketBits",
    "CompactSampleRecord",
    "DualGraphConfig",
    "EpochSampleIndex",
    "MAX_PARTNER_RESIDUES",
    "MmapPvvepModel",
    "ModalityDropoutConfig",
    "ModalityRegime",
    "MsaDepthTier",
    "MsaSourceKind",
    "MsaSupervisionPolicy",
    "NO_OFFSET",
    "NO_TIER_SLOT",
    "PVVEP_ALIGN",
    "PVVEP_HEADER_BYTES",
    "PVVEP_MAGIC",
    "PVVEP_MAX_MEMBERS",
    "PVVEP_VERSION",
    "PVVSHD_HEADER_BYTES",
    "PVVSHD_MAGIC",
    "PVVSHD_NUM_SECTIONS",
    "PVVSHD_RECORD_BYTES",
    "PVVSHD_SECTION_ALIGN",
    "PVVSHD_V2_MAGIC",
    "PVVSHD_V2_NUM_SECTIONS",
    "PVVSHD_V2_RECORD_BYTES",
    "PVVSHD_V2_VERSION",
    "PVVSHD_VERSION",
    "PvvepHeader",
    "PvvepMemberView",
    "PvvshdCorpus",
    "PvvshdSampleView",
    "PvvshdShard",
    "PvvshdTorchDataset",
    "RAW_VEP_RECORD_DTYPE",
    "RAW_VEP_RECORD_V2_DTYPE",
    "ResidueAuxBits",
    "SECTION_NAMES_V2",
    "SampleIndexMeta",
    "ShardVerificationSummary",
    "StratumWeightsConfig",
    "StructureModality",
    "TokenBatchConfig",
    "TokenBudgetBatchSampler",
    "UNMAPPED_CLUSTER_ID",
    "VEP_BASE_NODE_DIM",
    "VEP_NODE_IN_DIM",
    "VepCorpusStratum",
    "blis_linear_numpy",
    "build_compact_sample_numpy",
    "build_dual_graph_numpy",
    "compute_geom_features_numpy",
    "compute_member_stride_bytes",
    "compute_reciprocal_edge_slots",
    "compute_vep_edge_in_dim",
    "crc32c",
    "export_pvvep_binary",
    "make_sample_rng",
    "numpy_infer_pvvep",
    "numpy_multi_mutant_delta_e",
    "numpy_single_mutant_delta_e",
    "pack_linear_blis_packed_weights",
    "scan_corpus_metadata",
    "verify_pvvshd_corpus",
]
