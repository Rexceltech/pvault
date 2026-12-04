# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy mmap PVVSHD01 multimodal VEP training dataset loader and shard verifier."""

from .constants import (
    AuxPresenceFlags,
    MsaDepthTier,
    MsaSourceKind,
    NO_OFFSET,
    NO_TIER_SLOT,
    PVVSHD_HEADER_BYTES,
    PVVSHD_MAGIC,
    PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_VERSION,
    RAW_VEP_RECORD_DTYPE,
    ResidueAuxBits,
    StructureModality,
    UNMAPPED_CLUSTER_ID,
    VepCorpusStratum,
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

__all__ = [
    "ApcMiCsrView",
    "AuxPresenceFlags",
    "MsaDepthTier",
    "MsaSourceKind",
    "NO_OFFSET",
    "NO_TIER_SLOT",
    "PVVSHD_HEADER_BYTES",
    "PVVSHD_MAGIC",
    "PVVSHD_NUM_SECTIONS",
    "PVVSHD_RECORD_BYTES",
    "PVVSHD_SECTION_ALIGN",
    "PVVSHD_VERSION",
    "PvvshdCorpus",
    "PvvshdSampleView",
    "PvvshdShard",
    "PvvshdTorchDataset",
    "RAW_VEP_RECORD_DTYPE",
    "ResidueAuxBits",
    "ShardVerificationSummary",
    "StructureModality",
    "UNMAPPED_CLUSTER_ID",
    "VepCorpusStratum",
    "crc32c",
    "verify_pvvshd_corpus",
]
