# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy mmap PVTSHD01/02/03/04 shard loader, integrity verifier, feature builder, and balanced sampler."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import mmap
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from .augment import (
    AugmentConfig,
    RawProteinSample,
    apply_construct_augmentations,
    apply_msa_augmentations,
    apply_nterm_3d_jitter_or_dropout,
)
from .biophys_1d import compute_biophys_1d_features, compute_pssm_profile_features
from .constants import (
    ALL_SORTING_MASK,
    ALL_VALID_CRF_MASK,
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    BETA_OMP_MASK,
    COL_FLAGS_RESERVED_BIT7,
    DEFAULT_CLASS_WEIGHTS,
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_TIER_WEIGHTS,
    IDX_HAS_MSA,
    LOC10_VALID_BITMASK,
    MEM_ASSOC4_VALID_BITMASK,
    MSA_PROFILE_CHANNELS,
    NUM_CV_FOLDS,
    NUM_STATE_3DI,
    OMP_LOOP_MASK,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    PVTSHD_HEADER_BYTES,
    PVTSHD_NUM_SECTIONS,
    PVTSHD_RECORD_BYTES,
    PVTSHD_SECTION_ALIGN,
    PVTSHD_SECTION_DESC_BYTES,
    PVTSHD_SUPPORTED_FORMATS,
    PVTSHD_V1_VERSION,
    PVTSHD_V3_VERSION,
    PVTSHD_V4_VERSION,
    RAW_TOPO_RECORD_DTYPE,
    SLICE_3D_SLAB_CONF_V2,
    SLICE_3D_SLAB_V2,
    SLICE_MSA,
    STATE_3DI_FLAG_MASK,
    STATE_3DI_FLAG_SHIFT,
    STATE_3DI_IGNORE_INDEX,
    STRUCT_3D_CHANNELS_V1,
    STRUCT_3D_CHANNELS_V2,
    UNKNOWN_AA_U8,
    UNMAPPED_CLUSTER_ID,
    V5_SUPERVISION_VALID_BITMASK,
    ClassLossWeights,
    ClusterSourceKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    FeatureConfig,
    LabelSourceTier,
    LineageTax6,
    ModalityRegime,
    PresenceFlags,
    SlabSourceKind,
    TierLossWeights,
    TopoProteinClass,
    V5SupervisionFlags,
    coarse_tax_to_lineage_tax6,
    crc32c,
    feature_layout_for_struct3d_channels,
    neff_to_confidence,
)
from .crf import (
    CrfGrammar,
    ensure_mask_satisfiable_for_min_tm_duration,
    prepare_nll_label_masks,
    validate_min_tm_duration_aa,
    verify_mask_satisfiable_with_min_tm_duration,
)

__all__ = [
    "ClusterBalancedEpochSampler",
    "MmapTopoShard",
    "ModalityDropoutConfig",
    "PaddedBatch",
    "ProteinIndexRef",
    "SamplerConfig",
    "TopoShardCorpus",
    "TrainFilterConfig",
    "TrainFilterConfigDict",
    "TrainFilterStatsDict",
    "apply_contiguous_3d_span_mask",
    "apply_nterm_3d_prefix_mask",
    "apply_silver_slab_non_tm_mask",
    "assign_transitive_cv_folds",
    "build_protein_feature_array",
    "canonical_cluster_key_from_record",
    "collate_protein_batch",
    "compute_length_invariant_pos_features",
    "crc32c",
    "ensure_mask_satisfiable_for_min_tm_duration",
    "extract_state3di_targets",
    "filter_train_refs",
    "make_eval_batches",
    "open_pvtshd_shard",
    "verify_mask_satisfiable_with_min_tm_duration",
]

_HEADER_PREFIX_STRUCT = struct.Struct("<8sIIIIQHHI20sI")
_SECTION_DESC_STRUCT = struct.Struct("<QQII")
assert _HEADER_PREFIX_STRUCT.size == 64
assert _SECTION_DESC_STRUCT.size == PVTSHD_SECTION_DESC_BYTES


def _require_prob(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value!r}")


def _require_pos_float(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")


@dataclass(frozen=True, slots=True)
class ModalityDropoutConfig:
    """Structured training-time modality dropout, contiguous 3D span masking, N-term 3D jitter & slab dropout."""

    p_drop_msa: float = 0.50
    p_drop_3d: float = 0.50
    p_span_mask_3d: float = 0.30
    p_nterm_mask_3d: float = 0.0
    p_nterm_3d_jitter: float = 0.0
    p_drop_tax: float = 0.10
    p_drop_slab: float = 0.0
    silver_slab_mask_slab_conf_prob: float = 0.0
    nterm_span_min: int = 10
    nterm_span_max: int = 60
    nterm_3d_jitter_min: int = 1
    nterm_3d_jitter_max: int = 45
    internal_span_min: int = 10
    internal_span_max: int = 80

    def __post_init__(self) -> None:
        _require_prob("p_drop_msa", self.p_drop_msa)
        _require_prob("p_drop_3d", self.p_drop_3d)
        _require_prob("p_span_mask_3d", self.p_span_mask_3d)
        _require_prob("p_nterm_mask_3d", self.p_nterm_mask_3d)
        _require_prob("p_nterm_3d_jitter", self.p_nterm_3d_jitter)
        _require_prob("p_drop_tax", self.p_drop_tax)
        _require_prob("p_drop_slab", self.p_drop_slab)
        _require_prob("silver_slab_mask_slab_conf_prob", self.silver_slab_mask_slab_conf_prob)
        if self.nterm_span_min < 1 or self.nterm_span_min > self.nterm_span_max:
            raise ValueError(
                f"Invalid nterm_span range [{self.nterm_span_min}, {self.nterm_span_max}]"
            )
        if self.nterm_3d_jitter_min < 1 or self.nterm_3d_jitter_min > self.nterm_3d_jitter_max:
            raise ValueError(
                f"Invalid nterm_3d_jitter range [{self.nterm_3d_jitter_min}, {self.nterm_3d_jitter_max}]"
            )
        if self.internal_span_min < 1 or self.internal_span_min > self.internal_span_max:
            raise ValueError(
                f"Invalid internal_span range [{self.internal_span_min}, {self.internal_span_max}]"
            )


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    """Cluster-stratified temperature-balanced epoch sampler & token-budgeted batcher."""

    epoch_samples: int = 4096
    loc_only_epoch_samples: int = 0
    class_temp_alpha: float = 0.35
    alpha_tm_curated_cluster_boost: float = 3.0
    euk_oriented_alpha_tm_cluster_boost: float = 1.0
    euk_alpha_tm_cluster_boost: float = 1.0
    beta_omp_curated_cluster_boost: float = 1.0
    tat_curated_cluster_boost: float = 1.0
    beta_omp_quota_boost: float = 1.0
    beta_omp_oversample: float = 1.0
    tat_quota_boost: float = 1.0
    mtp_quota_boost: float = 1.0
    max_tokens_per_batch: int = 12288
    max_batch_size: int = 32
    length_jitter_aa: int = 32

    def __post_init__(self) -> None:
        if self.epoch_samples < 1:
            raise ValueError(f"epoch_samples must be >= 1, got {self.epoch_samples}")
        if self.loc_only_epoch_samples < 0:
            raise ValueError(
                f"loc_only_epoch_samples must be >= 0, got {self.loc_only_epoch_samples}"
            )
        if not math.isfinite(self.class_temp_alpha) or self.class_temp_alpha < 0.0:
            raise ValueError(
                f"class_temp_alpha must be finite and >= 0.0, got {self.class_temp_alpha!r}"
            )
        _require_pos_float("alpha_tm_curated_cluster_boost", self.alpha_tm_curated_cluster_boost)
        _require_pos_float(
            "euk_oriented_alpha_tm_cluster_boost", self.euk_oriented_alpha_tm_cluster_boost
        )
        _require_pos_float("euk_alpha_tm_cluster_boost", self.euk_alpha_tm_cluster_boost)
        _require_pos_float("beta_omp_curated_cluster_boost", self.beta_omp_curated_cluster_boost)
        _require_pos_float("tat_curated_cluster_boost", self.tat_curated_cluster_boost)
        _require_pos_float("beta_omp_quota_boost", self.beta_omp_quota_boost)
        _require_pos_float("beta_omp_oversample", self.beta_omp_oversample)
        _require_pos_float("tat_quota_boost", self.tat_quota_boost)
        _require_pos_float("mtp_quota_boost", self.mtp_quota_boost)
        if self.max_tokens_per_batch < 1 or self.max_batch_size < 1:
            raise ValueError("max_tokens_per_batch and max_batch_size must be >= 1")
        if self.length_jitter_aa < 0:
            raise ValueError(f"length_jitter_aa must be >= 0, got {self.length_jitter_aa}")


DEFAULT_SAMPLER_CONFIG = SamplerConfig()
DEFAULT_MODALITY_DROPOUT_CONFIG = ModalityDropoutConfig()


class TrainFilterConfigDict(TypedDict):
    """Typed JSON representation of TrainFilterConfig."""

    min_alpha_slab_score: float
    excluded_tiers: list[str]


class TrainFilterStatsDict(TypedDict):
    """Typed filter statistics returned by filter_train_refs."""

    input_train_proteins: int
    kept_train_proteins: int
    dropped_total: int
    dropped_alpha_slab_score: int
    dropped_short_sorting_fragments: int
    dropped_by_tier: dict[str, int]
    surviving_by_class: dict[str, int]


@dataclass(frozen=True, slots=True)
class TrainFilterConfig:
    """Training-split-only runtime filter preserving identical Fold-0 validation denominators."""

    min_alpha_slab_score: float = 12.0
    excluded_tiers: frozenset[LabelSourceTier] = frozenset()

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_alpha_slab_score) or self.min_alpha_slab_score < 0.0:
            raise ValueError(
                f"min_alpha_slab_score must be finite and >= 0.0, got {self.min_alpha_slab_score!r}"
            )
        for tier in self.excluded_tiers:
            if not isinstance(tier, LabelSourceTier):
                raise ValueError(f"excluded_tiers entries must be LabelSourceTier, got {tier!r}")

    def to_dict(self) -> TrainFilterConfigDict:
        return {
            "min_alpha_slab_score": self.min_alpha_slab_score,
            "excluded_tiers": sorted(t.display_name for t in self.excluded_tiers),
        }


DEFAULT_TRAIN_FILTER_CONFIG = TrainFilterConfig()


@dataclass
class MmapTopoShard:
    """Zero-copy read-only mmap view over one validated PVTSHD01 (6-ch), PVTSHD02 (10-ch), or PVTSHD03 (6-ch) shard."""

    shard_index: int
    path: Path
    _file: io.BufferedReader
    _mmap: mmap.mmap
    records: npt.NDArray[np.void]
    accession_offsets: npt.NDArray[np.uint32]
    accession_bytes: npt.NDArray[np.uint8]
    aa_u8: npt.NDArray[np.uint8]
    label_mask_u16: npt.NDArray[np.uint16]
    col_flags_u8: npt.NDArray[np.uint8]
    msa_profile_f32: npt.NDArray[np.float32]
    struct_3d_f32: npt.NDArray[np.float32]
    format_version: int = PVTSHD_V1_VERSION
    struct3d_channels: int = STRUCT_3D_CHANNELS_V1

    def accession(self, rec_idx: int) -> str:
        s = int(self.accession_offsets[rec_idx])
        e = int(self.accession_offsets[rec_idx + 1])
        return bytes(self.accession_bytes[s:e]).decode("utf-8")

    def close(self) -> None:
        self.records = np.empty(0, dtype=RAW_TOPO_RECORD_DTYPE)
        self.accession_offsets = np.empty(0, dtype=np.uint32)
        self.accession_bytes = np.empty(0, dtype=np.uint8)
        self.aa_u8 = np.empty(0, dtype=np.uint8)
        self.label_mask_u16 = np.empty(0, dtype=np.uint16)
        self.col_flags_u8 = np.empty(0, dtype=np.uint8)
        self.msa_profile_f32 = np.empty((0, MSA_PROFILE_CHANNELS), dtype=np.float32)
        self.struct_3d_f32 = np.empty((0, self.struct3d_channels), dtype=np.float32)
        if not self._file.closed:
            self._file.close()
        if not self._mmap.closed:
            with contextlib.suppress(BufferError):
                self._mmap.close()


def extract_state3di_targets(col_flags_u8: npt.NDArray[np.uint8]) -> npt.NDArray[np.int64]:
    """Decodes PVTSHD03 col_flags_u8 bits 2..=6 into State3Di-v2 class targets (0..=19 or -100 ignore)."""
    raw = (col_flags_u8.astype(np.int64, copy=False) >> STATE_3DI_FLAG_SHIFT) & STATE_3DI_FLAG_MASK
    valid = (raw >= 1) & (raw <= NUM_STATE_3DI)
    return np.where(valid, raw - 1, np.int64(STATE_3DI_IGNORE_INDEX))


def _validate_shard_relational_invariants(
    records: npt.NDArray[np.void],
    accession_offsets: npt.NDArray[np.uint32],
    accession_bytes: npt.NDArray[np.uint8],
    aa_u8: npt.NDArray[np.uint8],
    label_mask_u16: npt.NDArray[np.uint16],
    col_flags_u8: npt.NDArray[np.uint8],
    msa_profile_f32: npt.NDArray[np.float32],
    struct_3d_f32: npt.NDArray[np.float32],
    total_residues: int,
    format_version: int,
    shard_label: str,
) -> None:
    """Fail-closed relational & numerical bounds check matching Rust PvtshdShardView."""
    if accession_offsets.size == 0 or int(accession_offsets[0]) != 0:
        raise ValueError(f"{shard_label}: accession_offsets[0] must be 0")
    if int(accession_offsets[-1]) != int(accession_bytes.size):
        raise ValueError(f"{shard_label}: accession_offsets[-1] != accession_bytes length")
    if accession_offsets.size > 1 and bool(np.any(accession_offsets[1:] < accession_offsets[:-1])):
        raise ValueError(f"{shard_label}: non-monotonic accession_offsets")

    if records.size > 0:
        seq_lens = records["seq_len"].astype(np.uint64, copy=False)
        if bool(np.any(seq_lens == 0)):
            raise ValueError(f"{shard_label}: record has seq_len == 0")
        res_offsets = records["res_offset"]
        if bool(np.any(res_offsets > np.uint64(total_residues))) or bool(
            np.any(seq_lens > (np.uint64(total_residues) - res_offsets))
        ):
            raise ValueError(f"{shard_label}: record res_offset + seq_len exceeds total_residues")

        n_eff = records["n_eff"]
        if not bool(np.all(np.isfinite(n_eff))) or bool(np.any(n_eff < 1.0)):
            raise ValueError(f"{shard_label}: non-finite or <1.0 n_eff")
        if not bool(np.all(np.isfinite(records["slab_orientation_score"]))):
            raise ValueError(f"{shard_label}: non-finite slab_orientation_score")

        if bool(np.any(records["primary_class"] >= len(TopoProteinClass))):
            raise ValueError(f"{shard_label}: primary_class discriminant out of range")
        if bool(np.any(records["label_tier"] >= len(LabelSourceTier))):
            raise ValueError(f"{shard_label}: label_tier discriminant out of range")
        if bool(np.any(records["coarse_tax"] >= len(CoarseTaxonomy))):
            raise ValueError(f"{shard_label}: coarse_tax discriminant out of range")
        if bool(np.any(records["lineage_tax6"] >= len(LineageTax6))):
            raise ValueError(f"{shard_label}: lineage_tax6 discriminant out of range")
        if bool(np.any(records["cv_fold"] >= NUM_CV_FOLDS)):
            raise ValueError(f"{shard_label}: cv_fold discriminant out of range")
        if bool(np.any(records["slab_source"] >= len(SlabSourceKind))):
            raise ValueError(f"{shard_label}: slab_source discriminant out of range")
        if bool(np.any(records["cluster_source"] >= len(ClusterSourceKind))):
            raise ValueError(f"{shard_label}: cluster_source discriminant out of range")

        u30_bad = (records["cluster_source"] == ClusterSourceKind.UNIREF30) & (
            records["cluster_id"] == UNMAPPED_CLUSTER_ID
        )
        sp_bad = (records["cluster_source"] == ClusterSourceKind.SPROT2503) & (
            records["sprot_cluster_id"] == UNMAPPED_CLUSTER_ID
        )
        if bool(np.any(u30_bad)) or bool(np.any(sp_bad)):
            raise ValueError(f"{shard_label}: unmapped cluster_id for mapped cluster_source")

        if format_version == PVTSHD_V4_VERSION:
            loc10_m = records["loc10_mask"]
            mem4_m = records["mem_assoc4_mask"]
            v5_f = records["v5_supervision_flags"]
            if bool(np.any((loc10_m & (~LOC10_VALID_BITMASK & 0xFFFF)) != 0)):
                raise ValueError(f"{shard_label}: PVTSHD04 loc10_mask sets reserved bits 10..15")
            if bool(np.any((mem4_m & (~MEM_ASSOC4_VALID_BITMASK & 0xFF)) != 0)):
                raise ValueError(
                    f"{shard_label}: PVTSHD04 mem_assoc4_mask sets reserved bits 4..7"
                )
            if bool(np.any((v5_f & (~V5_SUPERVISION_VALID_BITMASK & 0xFF)) != 0)):
                raise ValueError(
                    f"{shard_label}: PVTSHD04 v5_supervision_flags sets reserved bits 5..7"
                )
            if bool(np.any(records["reserved_v4"] != 0)):
                raise ValueError(f"{shard_label}: PVTSHD04 reserved_v4 bytes must all be zero")
            any_sup = (
                v5_f
                & np.uint8(
                    int(
                        V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                        | V5SupervisionFlags.HAS_LOC10_LABEL
                        | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                    )
                )
            ) != 0
            if not bool(np.all(any_sup)):
                raise ValueError(
                    f"{shard_label}: PVTSHD04 record has zero supervision flags "
                    "(requires at least one of CRF/LOC10/MemAssoc4)"
                )
            has_loc = (v5_f & np.uint8(int(V5SupervisionFlags.HAS_LOC10_LABEL))) != 0
            if bool(np.any(has_loc & (loc10_m == 0))) or bool(np.any((~has_loc) & (loc10_m != 0))):
                raise ValueError(
                    f"{shard_label}: PVTSHD04 HAS_LOC10_LABEL flag inconsistent with loc10_mask"
                )
            has_mem = (v5_f & np.uint8(int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL))) != 0
            if bool(np.any(has_mem & (mem4_m == 0))) or bool(np.any((~has_mem) & (mem4_m != 0))):
                raise ValueError(
                    f"{shard_label}: PVTSHD04 HAS_MEM_ASSOC4_LABEL flag inconsistent with mem_assoc4_mask"
                )

    if total_residues > 0:
        if bool(np.any(aa_u8 > UNKNOWN_AA_U8)):
            raise ValueError(f"{shard_label}: aa_u8 contains values > {UNKNOWN_AA_U8}")
        if bool(np.any((label_mask_u16 & (~ALL_VALID_CRF_MASK & 0xFFFF)) != 0)):
            raise ValueError(f"{shard_label}: invalid label_mask_u16 (bits >= 13 set)")
        if format_version == PVTSHD_V4_VERSION:
            if bool(np.any(label_mask_u16 == 0)):
                # Only records with HAS_TOPOLOGY_CRF_LABEL == 0 (LOC10-only rows) may carry 0 masks.
                crf_flag = int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)
                for r_idx in range(records.size):
                    if (int(records[r_idx]["v5_supervision_flags"]) & crf_flag) != 0:
                        s_off = int(records[r_idx]["res_offset"])
                        e_off = s_off + int(records[r_idx]["seq_len"])
                        if bool(np.any(label_mask_u16[s_off:e_off] == 0)):
                            raise ValueError(
                                f"{shard_label}: PVTSHD04 record {r_idx} with HAS_TOPOLOGY_CRF_LABEL "
                                "contains zero label_mask_u16"
                            )
        elif bool(np.any(label_mask_u16 == 0)):
            raise ValueError(f"{shard_label}: invalid label_mask_u16 (zero mask)")
        if format_version in (PVTSHD_V3_VERSION, PVTSHD_V4_VERSION):
            if bool(np.any((col_flags_u8 & COL_FLAGS_RESERVED_BIT7) != 0)):
                raise ValueError(
                    f"{shard_label}: PVTSHD0{format_version} col_flags_u8 bit 7 must be 0"
                )
            s3di_plus1 = (col_flags_u8 >> STATE_3DI_FLAG_SHIFT) & STATE_3DI_FLAG_MASK
            if bool(np.any(s3di_plus1 > NUM_STATE_3DI)):
                raise ValueError(
                    f"{shard_label}: PVTSHD0{format_version} col_flags_u8 state_3di_plus1 > {NUM_STATE_3DI}"
                )
        if not bool(np.all(np.isfinite(msa_profile_f32))):
            raise ValueError(f"{shard_label}: non-finite value in msa_profile_f32")
        if not bool(np.all(np.isfinite(struct_3d_f32))):
            raise ValueError(f"{shard_label}: non-finite value in struct_3d_f32")


def _parse_mapped_shard(
    path: Path,
    file_obj: io.BufferedReader,
    mm: mmap.mmap,
    file_size: int,
    *,
    expected_sha256: str | None,
    expected_header_crc32c: int | None,
    verify_section_crc32c: bool,
) -> MmapTopoShard:
    view = memoryview(mm)
    try:
        (
            magic,
            version,
            shard_index,
            num_records,
            _flags,
            total_residues,
            msa_ch,
            s3d_ch,
            num_sections,
            _reserved,
            header_crc,
        ) = _HEADER_PREFIX_STRUCT.unpack_from(view, 0)

        expected_s3d_ch = PVTSHD_SUPPORTED_FORMATS.get((magic, version))
        if expected_s3d_ch is None:
            raise ValueError(
                f"{path.name}: unsupported (magic={magic!r}, version={version}) "
                "(expected PVTSHD01 v1, PVTSHD02 v2, PVTSHD03 v3, or PVTSHD04 v4)"
            )
        if msa_ch != MSA_PROFILE_CHANNELS or s3d_ch != expected_s3d_ch:
            raise ValueError(
                f"{path.name}: unexpected channel dims ({msa_ch}, {s3d_ch}) "
                f"for {magic.decode('ascii', errors='replace')} v{version} "
                f"(expected ({MSA_PROFILE_CHANNELS}, {expected_s3d_ch}))"
            )
        if num_sections != PVTSHD_NUM_SECTIONS:
            raise ValueError(f"{path.name}: unexpected section count {num_sections}")

        actual_hdr_crc = crc32c(view[64:256], init=crc32c(view[0:60]))
        if actual_hdr_crc != header_crc:
            raise ValueError(
                f"{path.name}: header CRC32C mismatch (stored {header_crc:#010x}, actual {actual_hdr_crc:#010x})"
            )
        if expected_header_crc32c is not None and header_crc != expected_header_crc32c:
            raise ValueError(
                f"{path.name}: header CRC32C mismatch vs manifest ({header_crc} != {expected_header_crc32c})"
            )

        if expected_sha256 is not None:
            actual_sha = hashlib.sha256(view).hexdigest()
            if actual_sha != expected_sha256.lower():
                raise ValueError(
                    f"{path.name}: SHA-256 mismatch (expected {expected_sha256}, actual {actual_sha})"
                )

        descs: list[tuple[int, int, int, int]] = []
        for idx in range(PVTSHD_NUM_SECTIONS):
            off, byte_len, sec_crc, elem_size = _SECTION_DESC_STRUCT.unpack_from(
                view, 64 + idx * PVTSHD_SECTION_DESC_BYTES
            )
            if off % PVTSHD_SECTION_ALIGN != 0:
                raise ValueError(f"{path.name}: section {idx} offset {off} not 64-byte aligned")
            end = off + byte_len
            if end > file_size:
                raise ValueError(
                    f"{path.name}: section {idx} range {off}..{end} exceeds {file_size}"
                )
            if verify_section_crc32c:
                actual_sec_crc = crc32c(view[off:end])
                if actual_sec_crc != sec_crc:
                    raise ValueError(
                        f"{path.name}: section {idx} CRC32C mismatch "
                        f"(stored {sec_crc:#010x}, actual {actual_sec_crc:#010x})"
                    )
            descs.append((off, byte_len, sec_crc, elem_size))
    finally:
        view.release()

    def _slice_array(
        sec_idx: int,
        dtype: npt.DTypeLike,
        expected_count: int,
        shape: tuple[int, ...] | None = None,
    ) -> npt.NDArray[Any]:
        off, byte_len, _crc, _es = descs[sec_idx]
        dt: np.dtype[Any] = np.dtype(dtype)
        expected_bytes = expected_count * dt.itemsize
        if byte_len != expected_bytes:
            raise ValueError(
                f"{path.name}: section {sec_idx} byte_len {byte_len} != expected {expected_bytes}"
            )
        arr: npt.NDArray[Any] = np.frombuffer(mm, dtype=dt, count=expected_count, offset=off)
        if shape is not None:
            arr = arr.reshape(shape)
        if arr.flags.owndata:
            raise AssertionError(f"{path.name}: section {sec_idx} unexpectedly copied data")
        return arr

    records: npt.NDArray[np.void] = _slice_array(0, RAW_TOPO_RECORD_DTYPE, num_records)
    accession_offsets: npt.NDArray[np.uint32] = _slice_array(1, "<u4", num_records + 1)
    acc_byte_len = descs[2][1]
    accession_bytes: npt.NDArray[np.uint8] = _slice_array(2, "u1", acc_byte_len)
    aa_u8: npt.NDArray[np.uint8] = _slice_array(3, "u1", total_residues)
    label_mask_u16: npt.NDArray[np.uint16] = _slice_array(4, "<u2", total_residues)
    col_flags_u8: npt.NDArray[np.uint8] = _slice_array(5, "u1", total_residues)
    msa_profile_f32: npt.NDArray[np.float32] = _slice_array(
        6, "<f4", total_residues * MSA_PROFILE_CHANNELS, shape=(total_residues, MSA_PROFILE_CHANNELS)
    )
    struct_3d_f32: npt.NDArray[np.float32] = _slice_array(
        7, "<f4", total_residues * expected_s3d_ch, shape=(total_residues, expected_s3d_ch)
    )

    try:
        _validate_shard_relational_invariants(
            records=records,
            accession_offsets=accession_offsets,
            accession_bytes=accession_bytes,
            aa_u8=aa_u8,
            label_mask_u16=label_mask_u16,
            col_flags_u8=col_flags_u8,
            msa_profile_f32=msa_profile_f32,
            struct_3d_f32=struct_3d_f32,
            total_residues=total_residues,
            format_version=version,
            shard_label=path.name,
        )
    except Exception:
        del (
            records,
            accession_offsets,
            accession_bytes,
            aa_u8,
            label_mask_u16,
            col_flags_u8,
            msa_profile_f32,
            struct_3d_f32,
        )
        raise

    return MmapTopoShard(
        shard_index=shard_index,
        path=path,
        _file=file_obj,
        _mmap=mm,
        records=records,
        accession_offsets=accession_offsets,
        accession_bytes=accession_bytes,
        aa_u8=aa_u8,
        label_mask_u16=label_mask_u16,
        col_flags_u8=col_flags_u8,
        msa_profile_f32=msa_profile_f32,
        struct_3d_f32=struct_3d_f32,
        format_version=version,
        struct3d_channels=expected_s3d_ch,
    )


def open_pvtshd_shard(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_header_crc32c: int | None = None,
    verify_section_crc32c: bool = False,
) -> MmapTopoShard:
    """Opens and strictly validates a single PVTSHD01/02/03 shard via zero-copy mmap + np.frombuffer."""
    file_obj = path.open("rb")
    mm: mmap.mmap | None = None
    try:
        file_size = os.fstat(file_obj.fileno()).st_size
        if file_size < PVTSHD_HEADER_BYTES:
            raise ValueError(
                f"{path.name}: truncated file ({file_size} < {PVTSHD_HEADER_BYTES} bytes)"
            )
        mm = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        return _parse_mapped_shard(
            path,
            file_obj,
            mm,
            file_size,
            expected_sha256=expected_sha256,
            expected_header_crc32c=expected_header_crc32c,
            verify_section_crc32c=verify_section_crc32c,
        )
    except Exception:
        if not file_obj.closed:
            file_obj.close()
        if mm is not None and not mm.closed:
            with contextlib.suppress(BufferError):
                mm.close()
        raise


@dataclass(frozen=True, slots=True)
class ProteinIndexRef:
    """Compact flat reference to one protein inside a loaded PVTSHD01/02/03/04 shard corpus."""

    shard_idx: int
    rec_idx: int
    seq_len: int
    primary_class: int
    label_tier: int
    coarse_tax: int
    cv_fold: int
    presence_flags: int
    cleavage_pos: int
    seq_hash64: int
    cluster_key: tuple[int, int]
    u30_cid: int | None = None
    sprot_cid: int | None = None
    slab_orientation_score: float = 0.0
    n_eff: float = 1.0
    lineage_tax6: int = 0
    loc10_mask: int = 0
    mem_assoc4_mask: int = 0
    v5_supervision_flags: int = int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)

    @property
    def has_topology_crf(self) -> bool:
        return (self.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)) != 0

    @property
    def has_loc10(self) -> bool:
        return (self.v5_supervision_flags & int(V5SupervisionFlags.HAS_LOC10_LABEL)) != 0

    @property
    def has_mem_assoc4(self) -> bool:
        return (self.v5_supervision_flags & int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL)) != 0

    @property
    def is_partial_gold_sp_tm(self) -> bool:
        return (self.v5_supervision_flags & int(V5SupervisionFlags.IS_PARTIAL_GOLD_SP_TM)) != 0

    @property
    def is_hard_neg_solenoid(self) -> bool:
        return (self.v5_supervision_flags & int(V5SupervisionFlags.IS_HARD_NEG_SOLENOID)) != 0


_LATENT23_MIN_CLEAVAGE_BY_CLASS: dict[int, int] = {
    int(TopoProteinClass.SEC_SPI): 4,
    int(TopoProteinClass.SEC_SPII): 3,
    int(TopoProteinClass.TAT): 4,
    int(TopoProteinClass.MTP): 2,
    int(TopoProteinClass.CTP): 2,
}


def filter_train_refs(
    train_refs: list[ProteinIndexRef],
    cfg: TrainFilterConfig,
    *,
    min_sorting_cleavage_for_latent23: bool = False,
) -> tuple[list[ProteinIndexRef], TrainFilterStatsDict]:
    """Filters training-split refs only; NEVER invoke on validation Fold-0 refs."""
    excluded_tier_ints = {int(t) for t in cfg.excluded_tiers}
    dropped_alpha_slab_score = 0
    dropped_short_sorting_fragments = 0
    dropped_by_tier: dict[str, int] = {t.display_name: 0 for t in sorted(cfg.excluded_tiers)}
    kept: list[ProteinIndexRef] = []

    for ref in train_refs:
        if ref.label_tier in excluded_tier_ints:
            t_name = LabelSourceTier(ref.label_tier).display_name
            dropped_by_tier[t_name] = dropped_by_tier.get(t_name, 0) + 1
            continue
        if (
            ref.primary_class == int(TopoProteinClass.ALPHA_TM)
            and ref.label_tier == int(LabelSourceTier.SILVER_SLAB_3D)
            and ref.slab_orientation_score < cfg.min_alpha_slab_score
        ):
            dropped_alpha_slab_score += 1
            continue
        if min_sorting_cleavage_for_latent23:
            min_len = _LATENT23_MIN_CLEAVAGE_BY_CLASS.get(ref.primary_class, 0)
            if (
                min_len > 0
                and (ref.presence_flags & int(PresenceFlags.HAS_EXACT_CLEAVAGE)) != 0
                and 0 < ref.cleavage_pos < min_len
            ):
                dropped_short_sorting_fragments += 1
                continue
        kept.append(ref)

    if not kept:
        raise ValueError(
            f"TrainFilterConfig ({cfg.to_dict()}) filtered out all {len(train_refs)} training proteins"
        )

    surviving_by_class: dict[str, int] = {c.display_name: 0 for c in TopoProteinClass}
    for ref in kept:
        surviving_by_class[TopoProteinClass(ref.primary_class).display_name] += 1

    stats: TrainFilterStatsDict = {
        "input_train_proteins": len(train_refs),
        "kept_train_proteins": len(kept),
        "dropped_total": len(train_refs) - len(kept),
        "dropped_alpha_slab_score": dropped_alpha_slab_score,
        "dropped_short_sorting_fragments": dropped_short_sorting_fragments,
        "dropped_by_tier": dropped_by_tier,
        "surviving_by_class": surviving_by_class,
    }
    return kept, stats


_CV_RARITY_RANK: dict[int, int] = {
    int(TopoProteinClass.TAT): 0,
    int(TopoProteinClass.SEC_SPII): 1,
    int(TopoProteinClass.BETA_OMP): 2,
    int(TopoProteinClass.CTP): 3,
    int(TopoProteinClass.MTP): 4,
    int(TopoProteinClass.SEC_SPI): 5,
    int(TopoProteinClass.ALPHA_TM): 6,
    int(TopoProteinClass.GLOBULAR): 7,
}


def assign_transitive_cv_folds(
    refs: list[ProteinIndexRef],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Deterministic permutation-invariant 5-fold assignment over transitive (u30, sprot, seq_hash64) closure."""
    n = len(refs)
    if n == 0:
        return [], []

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_u30: dict[int, int] = {}
    seen_sp: dict[int, int] = {}
    seen_hash: dict[int, int] = {}
    for idx, ref in enumerate(refs):
        if ref.u30_cid is not None:
            prev = seen_u30.get(ref.u30_cid)
            if prev is not None:
                _union(idx, prev)
            else:
                seen_u30[ref.u30_cid] = idx
        if ref.sprot_cid is not None:
            prev = seen_sp.get(ref.sprot_cid)
            if prev is not None:
                _union(idx, prev)
            else:
                seen_sp[ref.sprot_cid] = idx
        prev_h = seen_hash.get(ref.seq_hash64)
        if prev_h is not None:
            _union(idx, prev_h)
        else:
            seen_hash[ref.seq_hash64] = idx

    by_root: dict[int, list[int]] = {}
    for idx in range(n):
        by_root.setdefault(_find(idx), []).append(idx)

    def _rust_ord_key(ck: tuple[int, int]) -> tuple[int, int]:
        src, val = ck
        if src == ClusterSourceKind.UNIREF30:
            return (0, val)
        if src == ClusterSourceKind.SPROT2503:
            return (1, val)
        return (2, val)

    groups: list[tuple[int, int, int, tuple[int, int], tuple[int, int], list[int]]] = []
    for members in by_root.values():
        canon_ck = min((refs[i].cluster_key for i in members), key=_rust_ord_key)
        dom_cls, dom_tier = min(
            ((refs[i].primary_class, refs[i].label_tier) for i in members),
            key=lambda ct: (_CV_RARITY_RANK[ct[0]], ct[0], ct[1]),
        )
        groups.append(
            (_CV_RARITY_RANK[dom_cls], dom_tier, -len(members), _rust_ord_key(canon_ck), canon_ck, members)
        )

    groups.sort(key=lambda g: (g[0], g[1], g[2], g[3]))

    n_cls = len(TopoProteinClass)
    n_tier = len(LabelSourceTier)
    fold_ct = [[[0] * n_tier for _ in range(n_cls)] for _ in range(NUM_CV_FOLDS)]
    fold_c = [[0] * n_cls for _ in range(NUM_CV_FOLDS)]
    fold_p = [0] * NUM_CV_FOLDS

    out_folds = [0] * n
    out_keys: list[tuple[int, int]] = [(0, 0)] * n
    for _rank, dom_tier, _neg_sz, _ord_ck, canon_ck, members in groups:
        dom_cls = min(
            (refs[i].primary_class for i in members),
            key=lambda c: (_CV_RARITY_RANK[c], c),
        )
        best_f = min(
            range(NUM_CV_FOLDS),
            key=lambda f: (fold_ct[f][dom_cls][dom_tier], fold_c[f][dom_cls], fold_p[f], f),
        )
        fold_ct[best_f][dom_cls][dom_tier] += 1
        fold_c[best_f][dom_cls] += 1
        fold_p[best_f] += len(members)
        for i in members:
            out_folds[i] = best_f
            out_keys[i] = canon_ck
    return out_folds, out_keys


def canonical_cluster_key_from_record(rec: np.void) -> tuple[int, int]:
    """Extracts the canonical <30%-ID cluster key matching Rust CanonicalClusterKey."""
    src = int(rec["cluster_source"])
    if src == ClusterSourceKind.UNIREF30:
        return (src, int(rec["cluster_id"]))
    if src == ClusterSourceKind.SPROT2503:
        return (src, int(rec["sprot_cluster_id"]))
    return (ClusterSourceKind.SINGLETON_HASH, int(rec["seq_hash64"]))


def _resolve_lineage_tax6(raw_lineage: int, coarse_tax: int, format_version: int) -> int:
    """Resolves LineageTax6 with deterministic legacy fallback when PVTSHD01/02 byte 55 == 0."""
    if format_version < PVTSHD_V3_VERSION and raw_lineage == 0:
        return int(coarse_tax_to_lineage_tax6(CoarseTaxonomy(coarse_tax)))
    return int(LineageTax6(raw_lineage))


class TopoShardCorpus:
    """Zero-copy mmap corpus spanning manifest.json and all PVTSHD01/02/03 shards."""

    def __init__(
        self,
        shards_dir: Path,
        *,
        verify_sha256: bool = True,
        verify_section_crc32c: bool = False,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        manifest_path = self.shards_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found in {self.shards_dir}")

        manifest = cast(dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8")))
        magic_str = str(manifest.get("format_magic", ""))
        fmt_ver = int(manifest.get("format_version", -1))
        expected_s3d_ch = PVTSHD_SUPPORTED_FORMATS.get((magic_str.encode("ascii", errors="replace"), fmt_ver))
        if expected_s3d_ch is None:
            raise ValueError(
                f"Unsupported manifest (format_magic={magic_str!r}, format_version={fmt_ver})"
            )
        if int(manifest.get("record_byte_size", -1)) != PVTSHD_RECORD_BYTES:
            raise ValueError("Manifest record_byte_size mismatch")
        if int(manifest.get("header_byte_size", -1)) != PVTSHD_HEADER_BYTES:
            raise ValueError("Manifest header_byte_size mismatch")
        if int(manifest.get("msa_channels", -1)) != MSA_PROFILE_CHANNELS:
            raise ValueError("Manifest msa_channels mismatch")
        if int(manifest.get("struct3d_channels", -1)) != expected_s3d_ch:
            raise ValueError(
                f"Manifest struct3d_channels {manifest.get('struct3d_channels')} != expected {expected_s3d_ch} "
                f"for {magic_str} v{fmt_ver}"
            )

        self.format_version: int = fmt_ver
        self.struct3d_channels: int = expected_s3d_ch
        self.feature_dim: int = feature_layout_for_struct3d_channels(expected_s3d_ch)[0]
        self.manifest: dict[str, Any] = manifest
        self.grammar = CrfGrammar.from_manifest_dict(manifest["crf_grammar"])
        self.shards: list[MmapTopoShard] = []
        self.refs: list[ProteinIndexRef] = []
        self._biophys_cache: dict[tuple[int, int, bool], npt.NDArray[np.float32]] = {}

        try:
            for s_entry in manifest["shards"]:
                shard_path = self.shards_dir / str(s_entry["filename"])
                shard = open_pvtshd_shard(
                    shard_path,
                    expected_sha256=str(s_entry["sha256_hex"]) if verify_sha256 else None,
                    expected_header_crc32c=int(s_entry["header_crc32c"]),
                    verify_section_crc32c=verify_section_crc32c,
                )
                if shard.format_version != self.format_version or shard.struct3d_channels != self.struct3d_channels:
                    shard.close()
                    raise ValueError(
                        f"{shard_path.name}: shard format (v{shard.format_version}, {shard.struct3d_channels} 3D ch) "
                        f"mismatches manifest (v{self.format_version}, {self.struct3d_channels} 3D ch)"
                    )
                s_idx = len(self.shards)
                self.shards.append(shard)
                recs = shard.records
                for r_idx in range(recs.size):
                    rec = recs[r_idx]
                    u30_raw = int(rec["cluster_id"])
                    sp_raw = int(rec["sprot_cluster_id"])
                    c_tax = int(rec["coarse_tax"])
                    lin_tax6 = _resolve_lineage_tax6(
                        int(rec["lineage_tax6"]), c_tax, shard.format_version
                    )
                    if shard.format_version >= PVTSHD_V4_VERSION:
                        loc10_m = int(rec["loc10_mask"])
                        mem4_m = int(rec["mem_assoc4_mask"])
                        v5_flags = int(rec["v5_supervision_flags"])
                    else:
                        loc10_m = 0
                        mem4_m = 0
                        v5_flags = int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)
                    self.refs.append(
                        ProteinIndexRef(
                            shard_idx=s_idx,
                            rec_idx=r_idx,
                            seq_len=int(rec["seq_len"]),
                            primary_class=int(rec["primary_class"]),
                            label_tier=int(rec["label_tier"]),
                            coarse_tax=c_tax,
                            cv_fold=int(rec["cv_fold"]),
                            presence_flags=int(rec["presence_flags"]),
                            cleavage_pos=int(rec["cleavage_pos"]),
                            seq_hash64=int(rec["seq_hash64"]),
                            cluster_key=canonical_cluster_key_from_record(rec),
                            u30_cid=None if u30_raw == UNMAPPED_CLUSTER_ID else u30_raw,
                            sprot_cid=None if sp_raw == UNMAPPED_CLUSTER_ID else sp_raw,
                            slab_orientation_score=float(rec["slab_orientation_score"]),
                            n_eff=float(rec["n_eff"]),
                            lineage_tax6=lin_tax6,
                            loc10_mask=loc10_m,
                            mem_assoc4_mask=mem4_m,
                            v5_supervision_flags=v5_flags,
                        )
                    )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._biophys_cache.clear()
        for shard in self.shards:
            shard.close()
        self.shards.clear()

    def get_cached_biophys_1d(
        self,
        ref: ProteinIndexRef,
        aa_u8: npt.NDArray[np.uint8],
        *,
        include_v5_motifs: bool,
    ) -> npt.NDArray[np.float32]:
        """Lazily caches deterministic 1D biophysical features for unmodified shard sequences."""
        key = (ref.shard_idx, ref.rec_idx, include_v5_motifs)
        cached = self._biophys_cache.get(key)
        if cached is not None:
            return cached
        arr = compute_biophys_1d_features(aa_u8, include_v5_motifs=include_v5_motifs)
        arr.setflags(write=False)
        self._biophys_cache[key] = arr
        return arr

    def __enter__(self) -> TopoShardCorpus:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def split_train_val(
        self,
        val_fold: int = 0,
        *,
        recompute_transitive_folds: bool | None = False,
    ) -> tuple[list[ProteinIndexRef], list[ProteinIndexRef]]:
        """Partitions corpus into train_folds and val_fold while asserting 0 overlap across
        cluster_key, u30_cid, sprot_cid, and seq_hash64.

        When `recompute_transitive_folds is None`, automatically preserves precomputed Rust
        `folds.rs` N-term 70-aa + SW + LOC10 folds on PVTSHD04 (`format_version >= 4`,
        `INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`) while recomputing transitive folds on legacy PVTSHD01..03.
        """
        if val_fold < 0 or val_fold >= NUM_CV_FOLDS:
            raise ValueError(f"val_fold must be in 0..{NUM_CV_FOLDS - 1}, got {val_fold}")

        effective_recompute = (
            self.format_version < PVTSHD_V4_VERSION
            if recompute_transitive_folds is None
            else bool(recompute_transitive_folds)
        )
        if effective_recompute:
            t_folds, t_keys = assign_transitive_cv_folds(self.refs)
            active_refs = [
                ProteinIndexRef(
                    shard_idx=r.shard_idx,
                    rec_idx=r.rec_idx,
                    seq_len=r.seq_len,
                    primary_class=r.primary_class,
                    label_tier=r.label_tier,
                    coarse_tax=r.coarse_tax,
                    cv_fold=tf,
                    presence_flags=r.presence_flags,
                    cleavage_pos=r.cleavage_pos,
                    seq_hash64=r.seq_hash64,
                    cluster_key=tk,
                    u30_cid=r.u30_cid,
                    sprot_cid=r.sprot_cid,
                    slab_orientation_score=r.slab_orientation_score,
                    n_eff=r.n_eff,
                    lineage_tax6=r.lineage_tax6,
                    loc10_mask=r.loc10_mask,
                    mem_assoc4_mask=r.mem_assoc4_mask,
                    v5_supervision_flags=r.v5_supervision_flags,
                )
                for r, tf, tk in zip(self.refs, t_folds, t_keys, strict=True)
            ]
        else:
            active_refs = self.refs

        train_refs = [r for r in active_refs if r.cv_fold != val_fold]
        val_refs = [r for r in active_refs if r.cv_fold == val_fold]

        cluster_overlap = {r.cluster_key for r in train_refs} & {r.cluster_key for r in val_refs}
        if cluster_overlap:
            raise ValueError(
                f"CV leakage detected: {len(cluster_overlap)} clusters overlap between train and val fold {val_fold}"
            )
        u30_overlap = {r.u30_cid for r in train_refs if r.u30_cid is not None} & {
            r.u30_cid for r in val_refs if r.u30_cid is not None
        }
        if u30_overlap:
            raise ValueError(
                f"CV leakage detected: {len(u30_overlap)} UniRef30 clusters overlap between train and val fold {val_fold}"
            )
        sp_overlap = {r.sprot_cid for r in train_refs if r.sprot_cid is not None} & {
            r.sprot_cid for r in val_refs if r.sprot_cid is not None
        }
        if sp_overlap:
            raise ValueError(
                f"CV leakage detected: {len(sp_overlap)} sprot2503 clusters overlap between train and val fold {val_fold}"
            )
        hash_overlap = {r.seq_hash64 for r in train_refs} & {r.seq_hash64 for r in val_refs}
        if hash_overlap:
            raise ValueError(
                f"CV leakage detected: {len(hash_overlap)} seq_hash64 overlap between train and val fold {val_fold}"
            )
        return train_refs, val_refs

    def slice_protein_views(
        self, ref: ProteinIndexRef
    ) -> tuple[
        npt.NDArray[np.uint8],
        npt.NDArray[np.uint16],
        npt.NDArray[np.uint8],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
    ]:
        """Returns zero-copy views (aa_u8, label_mask_u16, col_flags_u8, msa_f32, s3d_f32)."""
        shard = self.shards[ref.shard_idx]
        rec = shard.records[ref.rec_idx]
        start = int(rec["res_offset"])
        end = start + ref.seq_len
        return (
            shard.aa_u8[start:end],
            shard.label_mask_u16[start:end],
            shard.col_flags_u8[start:end],
            shard.msa_profile_f32[start:end],
            shard.struct_3d_f32[start:end],
        )


def compute_length_invariant_pos_features(seq_len: int) -> npt.NDArray[np.float32]:
    """Computes 5 strictly length-invariant saturating N/C-term features [L, 5] in [0, 1]."""
    pos = np.arange(seq_len, dtype=np.float32)
    out = np.empty((seq_len, 5), dtype=np.float32)
    out[:, 0] = np.minimum(pos / 80.0, 1.0)
    out[:, 1] = np.exp(-pos / 20.0)
    out[:, 2] = np.exp(-pos / 60.0)
    out[:, 3] = 0.0
    if seq_len > 0:
        out[0, 3] = 1.0
    out[:, 4] = np.exp(-((seq_len - 1) - pos) / 20.0)
    return out


def apply_nterm_3d_prefix_mask(
    s3d_out: npt.NDArray[np.float32],
    rng: np.random.Generator,
    cfg: ModalityDropoutConfig,
) -> tuple[int, int]:
    """Zeros a class-independent contiguous N-terminal 3D span 0..U[min, max] in-place; returns (0, width)."""
    seq_len = int(s3d_out.shape[0])
    if seq_len <= 2:
        return 0, 0
    hi = min(cfg.nterm_span_max, seq_len - 1)
    lo = min(cfg.nterm_span_min, hi)
    width = int(rng.integers(lo, hi + 1))
    s3d_out[:width, :] = 0.0
    return 0, width


def apply_contiguous_3d_span_mask(
    s3d_out: npt.NDArray[np.float32],
    rng: np.random.Generator,
    cfg: ModalityDropoutConfig,
    *,
    include_nterm: bool = True,
) -> tuple[int, int]:
    """Zeros a class-independent contiguous N-term, C-term, or internal 3D span in-place; returns (start, end)."""
    seq_len = int(s3d_out.shape[0])
    if seq_len <= 2:
        return 0, 0
    mode = int(rng.integers(0, 3)) if include_nterm else int(rng.integers(1, 3))
    if mode == 0:
        return apply_nterm_3d_prefix_mask(s3d_out, rng, cfg)
    if mode == 1:
        hi = min(cfg.nterm_span_max, seq_len - 1)
        lo = min(cfg.nterm_span_min, hi)
        width = int(rng.integers(lo, hi + 1))
        s3d_out[seq_len - width :, :] = 0.0
        return seq_len - width, seq_len
    hi = min(cfg.internal_span_max, seq_len - 1)
    lo = min(cfg.internal_span_min, hi)
    width = int(rng.integers(lo, hi + 1))
    max_start = seq_len - width
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    s3d_out[start : start + width, :] = 0.0
    return start, start + width


@dataclass(frozen=True, slots=True)
class BuiltProteinSample:
    """Feature tensor + post-augmentation metadata + LUPI & LOC10/MemAssoc4 targets for one protein."""

    features: npt.NDArray[np.float32]
    label_mask_u16: npt.NDArray[np.uint16]
    cleavage_pos: int
    presence_flags: int
    dssp_targets: npt.NDArray[np.int64]
    hse_targets: npt.NDArray[np.float32]
    state3di_targets: npt.NDArray[np.int64]
    lupi_mask: npt.NDArray[np.bool_]
    lineage_tax6: int = 0
    primary_class: int = 0
    has_topology_crf: bool = True
    loc10_mask: int = 0
    mem_assoc4_mask: int = 0
    loc10_loss_mask: bool = False
    mem_assoc4_loss_mask: bool = False
    is_synthetic_chimera: bool = False


def build_protein_sample_with_targets(
    corpus: TopoShardCorpus,
    ref: ProteinIndexRef,
    *,
    regime: ModalityRegime | None = None,
    dropout_cfg: ModalityDropoutConfig | None = None,
    augment_cfg: AugmentConfig | None = None,
    rng: np.random.Generator | None = None,
    adversarial_mask_nterm_3d_aa: int = 0,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
    min_tm_duration_aa: int = 1,
    chimera_donor_ref: ProteinIndexRef | None = None,
) -> BuiltProteinSample:
    """Constructs [L, 59|61|63|77|79|81|87] float32 features, uint16 masks, LUPI & LOC10/MemAssoc4 targets.

    Construct augmentations (chimera splicing, mature cropping, synthetic tags, benign point jitter)
    execute strictly BEFORE pos_enc, PSSM profile features, biophys_1d, nterm_orient_targets, and
    LUPI target extraction (INV-B5, INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1).
    """
    aa_v, mask_v, flags_v, msa_v, s3d_v = corpus.slice_protein_views(ref)
    raw_sample = RawProteinSample(
        aa_u8=aa_v,
        label_mask_u16=mask_v,
        col_flags_u8=flags_v,
        msa_f32=msa_v,
        s3d_f32=s3d_v,
        n_eff=ref.n_eff,
        cleavage_pos=ref.cleavage_pos,
        presence_flags=ref.presence_flags,
        primary_class=ref.primary_class,
        loc10_mask=ref.loc10_mask,
        mem_assoc4_mask=ref.mem_assoc4_mask,
        v5_supervision_flags=ref.v5_supervision_flags,
        is_synthetic_chimera=False,
    )
    if regime is None and augment_cfg is not None and augment_cfg.any_enabled and rng is not None:
        donor_raw: RawProteinSample | None = None
        if chimera_donor_ref is not None and augment_cfg.p_chimera > 0.0:
            d_aa, d_mask, d_flags, d_msa, d_s3d = corpus.slice_protein_views(chimera_donor_ref)
            donor_raw = RawProteinSample(
                aa_u8=d_aa,
                label_mask_u16=d_mask,
                col_flags_u8=d_flags,
                msa_f32=d_msa,
                s3d_f32=d_s3d,
                n_eff=chimera_donor_ref.n_eff,
                cleavage_pos=chimera_donor_ref.cleavage_pos,
                presence_flags=chimera_donor_ref.presence_flags,
                primary_class=chimera_donor_ref.primary_class,
                loc10_mask=chimera_donor_ref.loc10_mask,
                mem_assoc4_mask=chimera_donor_ref.mem_assoc4_mask,
                v5_supervision_flags=chimera_donor_ref.v5_supervision_flags,
            )
        raw_sample = apply_construct_augmentations(
            raw_sample,
            augment_cfg,
            rng,
            min_tm_duration_aa=min_tm_duration_aa,
            chimera_donor=donor_raw,
        )

    aa_u8 = raw_sample.aa_u8
    label_mask_u16 = raw_sample.label_mask_u16
    col_flags_u8 = raw_sample.col_flags_u8
    msa_f32 = raw_sample.msa_f32
    s3d_f32 = raw_sample.s3d_f32
    seq_len = int(aa_u8.shape[0])

    layout = feature_cfg.resolve_layout(
        corpus.struct3d_channels, format_version=corpus.format_version
    )
    feat_dim = layout.feature_dim
    effective_s3d = layout.effective_s3d_ch
    slice_pssm = layout.slice_pssm
    slice_3d = layout.slice_3d
    slice_tax = layout.slice_tax
    slice_pos = layout.slice_pos
    slice_biophys = layout.slice_biophys
    has_slab_layout = effective_s3d == STRUCT_3D_CHANNELS_V2
    feats = np.zeros((seq_len, feat_dim), dtype=np.float32)

    # 1. 21-ch AA one-hot
    row_idx = np.arange(seq_len, dtype=np.intp)
    feats[row_idx, aa_u8] = 1.0

    # Determine active modalities
    if regime is not None:
        use_msa = regime.use_msa
        use_3d = regime.use_3d
        drop_tax = False
        nterm_mask_3d = False
        nterm_3d_jitter = False
        span_mask_3d = False
        drop_slab = False
        mask_silver_slab_conf = False
    elif dropout_cfg is not None and rng is not None:
        use_msa = bool(rng.random() >= dropout_cfg.p_drop_msa)
        use_3d = bool(rng.random() >= dropout_cfg.p_drop_3d)
        drop_tax = bool(rng.random() < dropout_cfg.p_drop_tax)
        nterm_mask_3d = (
            use_3d
            and dropout_cfg.p_nterm_mask_3d > 0.0
            and bool(rng.random() < dropout_cfg.p_nterm_mask_3d)
        )
        nterm_3d_jitter = (
            use_3d
            and dropout_cfg.p_nterm_3d_jitter > 0.0
            and bool(rng.random() < dropout_cfg.p_nterm_3d_jitter)
        )
        span_mask_3d = (
            use_3d
            and dropout_cfg.p_span_mask_3d > 0.0
            and bool(rng.random() < dropout_cfg.p_span_mask_3d)
        )
        drop_slab = (
            has_slab_layout
            and use_3d
            and dropout_cfg.p_drop_slab > 0.0
            and bool(rng.random() < dropout_cfg.p_drop_slab)
        )
        mask_silver_slab_conf = (
            has_slab_layout
            and use_3d
            and (not drop_slab)
            and ref.label_tier == int(LabelSourceTier.SILVER_SLAB_3D)
            and dropout_cfg.silver_slab_mask_slab_conf_prob > 0.0
            and bool(rng.random() < dropout_cfg.silver_slab_mask_slab_conf_prob)
        )
    else:
        use_msa = True
        use_3d = True
        drop_tax = False
        nterm_mask_3d = False
        nterm_3d_jitter = False
        span_mask_3d = False
        drop_slab = False
        mask_silver_slab_conf = False

    # 2. 22-ch MSA + 1-ch continuous N_eff confidence + optional 3-ch PSSM profile features
    if use_msa:
        if regime is None and augment_cfg is not None and rng is not None:
            msa_aug, conf_aug = apply_msa_augmentations(
                aa_u8,
                msa_f32,
                col_flags_u8,
                raw_sample.n_eff,
                augment_cfg,
                rng,
                use_continuous_neff=feature_cfg.use_continuous_neff,
            )
            feats[:, SLICE_MSA] = msa_aug
            feats[:, IDX_HAS_MSA] = conf_aug
        else:
            has_msa = ((col_flags_u8 & int(ColFlags.HAS_MSA_COL)) != 0).astype(np.float32)
            feats[:, SLICE_MSA] = msa_f32 * has_msa[:, None]
            scale_msa = (
                np.float32(neff_to_confidence(raw_sample.n_eff))
                if feature_cfg.use_continuous_neff
                else np.float32(1.0)
            )
            feats[:, IDX_HAS_MSA] = has_msa * scale_msa
        if slice_pssm is not None:
            feats[:, slice_pssm] = compute_pssm_profile_features(
                feats[:, SLICE_MSA], feats[:, IDX_HAS_MSA] > 0.0
            )

    # 3. 6-ch (v1/v3/v4) or 10-ch (v2 slab-enabled) 3D + LUPI dropped-3D mask tracking (INV-B4)
    has_3d_bool = (col_flags_u8 & int(ColFlags.HAS_3D_COL)) != 0
    s3d_dropped_at = np.zeros((seq_len,), dtype=np.bool_)
    if use_3d:
        has_3d = has_3d_bool.astype(np.float32)
        feats[:, slice_3d] = s3d_f32[:, :effective_s3d] * has_3d[:, None]
        if nterm_mask_3d and dropout_cfg is not None and rng is not None:
            s_i, e_i = apply_nterm_3d_prefix_mask(feats[:, slice_3d], rng, dropout_cfg)
            s3d_dropped_at[s_i:e_i] = True
        if nterm_3d_jitter and dropout_cfg is not None and rng is not None:
            s_i, e_i, dropped_j = apply_nterm_3d_jitter_or_dropout(
                feats[:, slice_3d],
                has_3d_bool & (~s3d_dropped_at),
                rng,
                min_width=dropout_cfg.nterm_3d_jitter_min,
                max_width=dropout_cfg.nterm_3d_jitter_max,
            )
            if dropped_j:
                s3d_dropped_at[s_i:e_i] = True
        if span_mask_3d and dropout_cfg is not None and rng is not None:
            s_i, e_i = apply_contiguous_3d_span_mask(
                feats[:, slice_3d],
                rng,
                dropout_cfg,
                include_nterm=(dropout_cfg.p_nterm_mask_3d == 0.0),
            )
            s3d_dropped_at[s_i:e_i] = True
        if adversarial_mask_nterm_3d_aa > 0:
            k = min(adversarial_mask_nterm_3d_aa, seq_len)
            feats[:k, slice_3d] = 0.0
            s3d_dropped_at[:k] = True
        if has_slab_layout:
            if drop_slab or mask_slab_channels:
                feats[:, SLICE_3D_SLAB_V2] = 0.0
            elif mask_silver_slab_conf:
                feats[:, SLICE_3D_SLAB_CONF_V2] = 0.0
    else:
        s3d_dropped_at[:] = True

    # Privileged LUPI targets (extracted post-augmentation; supervised strictly where has_3d_bool & s3d_dropped_at)
    lupi_mask = has_3d_bool & s3d_dropped_at
    dssp_slice = s3d_f32[:, :3]
    dssp_sum = dssp_slice.sum(axis=1)
    dssp_targets = np.where(
        has_3d_bool & (dssp_sum > 0.5),
        np.argmax(dssp_slice, axis=1).astype(np.int64),
        np.int64(STATE_3DI_IGNORE_INDEX),
    )
    hse_targets = s3d_f32[:, 3].astype(np.float32, copy=True)
    state3di_targets = extract_state3di_targets(col_flags_u8)

    # 4. 4-ch CoarseTaxonomy OR 6-ch LineageTax6 one-hot
    if feature_cfg.use_lineage_tax6:
        tax_code = int(LineageTax6.UNKNOWN) if drop_tax else ref.lineage_tax6
        effective_lineage_tax6 = tax_code
    else:
        tax_code = int(CoarseTaxonomy.UNKNOWN) if drop_tax else ref.coarse_tax
        effective_lineage_tax6 = int(LineageTax6.UNKNOWN) if drop_tax else ref.lineage_tax6
    feats[:, slice_tax.start + tax_code] = 1.0

    # 5. 5-ch length-invariant N/C-terminal positional encodings
    feats[:, slice_pos] = compute_length_invariant_pos_features(seq_len)

    # 6. Optional 18-ch or 23-ch deterministic pure-Rust-portable 1D biophysical channels at tail
    if slice_biophys is not None:
        if aa_u8 is aa_v:
            feats[:, slice_biophys] = corpus.get_cached_biophys_1d(
                ref, aa_u8, include_v5_motifs=feature_cfg.use_v5_motifs
            )
        else:
            feats[:, slice_biophys] = compute_biophys_1d_features(
                aa_u8, include_v5_motifs=feature_cfg.use_v5_motifs
            )

    has_topo_crf = (
        raw_sample.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)
    ) != 0
    has_loc10 = (
        (not raw_sample.is_synthetic_chimera)
        and (raw_sample.v5_supervision_flags & int(V5SupervisionFlags.HAS_LOC10_LABEL)) != 0
        and raw_sample.loc10_mask != 0
    )
    has_mem4 = (
        (not raw_sample.is_synthetic_chimera)
        and (raw_sample.v5_supervision_flags & int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL)) != 0
        and raw_sample.mem_assoc4_mask != 0
    )

    return BuiltProteinSample(
        features=feats,
        label_mask_u16=label_mask_u16,
        cleavage_pos=raw_sample.cleavage_pos,
        presence_flags=raw_sample.presence_flags,
        dssp_targets=dssp_targets,
        hse_targets=hse_targets,
        state3di_targets=state3di_targets,
        lupi_mask=lupi_mask,
        lineage_tax6=effective_lineage_tax6,
        primary_class=raw_sample.primary_class,
        has_topology_crf=has_topo_crf,
        loc10_mask=0 if raw_sample.is_synthetic_chimera else raw_sample.loc10_mask,
        mem_assoc4_mask=0 if raw_sample.is_synthetic_chimera else raw_sample.mem_assoc4_mask,
        loc10_loss_mask=has_loc10,
        mem_assoc4_loss_mask=has_mem4,
        is_synthetic_chimera=raw_sample.is_synthetic_chimera,
    )


def build_protein_feature_array(
    corpus: TopoShardCorpus,
    ref: ProteinIndexRef,
    *,
    regime: ModalityRegime | None = None,
    dropout_cfg: ModalityDropoutConfig | None = None,
    augment_cfg: AugmentConfig | None = None,
    rng: np.random.Generator | None = None,
    adversarial_mask_nterm_3d_aa: int = 0,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint16]]:
    """Constructs [L, 59|61|63|77|79|81] float32 features and [L] uint16 CRF masks."""
    built = build_protein_sample_with_targets(
        corpus,
        ref,
        regime=regime,
        dropout_cfg=dropout_cfg,
        augment_cfg=augment_cfg,
        rng=rng,
        adversarial_mask_nterm_3d_aa=adversarial_mask_nterm_3d_aa,
        feature_cfg=feature_cfg,
        mask_slab_channels=mask_slab_channels,
    )
    return built.features, built.label_mask_u16


def apply_silver_slab_non_tm_mask(
    label_mask_u16: npt.NDArray[np.uint16],
    ref: ProteinIndexRef,
    *,
    min_boundary_dist_aa: int = 3,
) -> npt.NDArray[np.uint16]:
    """Applies topology-disjoint partial-label widening on SilverSlab3d non-TM regions."""
    if ref.label_tier != int(LabelSourceTier.SILVER_SLAB_3D):
        return label_mask_u16
    if ref.primary_class == int(TopoProteinClass.ALPHA_TM):
        loop_mask = ALPHA_LOOP_MASK
        tm_mask = ALPHA_TM_MASK
        restrict_barrel = False
    elif ref.primary_class == int(TopoProteinClass.BETA_OMP):
        loop_mask = OMP_LOOP_MASK
        tm_mask = BETA_OMP_MASK
        restrict_barrel = True
    else:
        return label_mask_u16

    m = np.asarray(label_mask_u16, dtype=np.uint16)
    seq_len = int(m.shape[0])
    if seq_len == 0:
        return m

    strict_tm = ((m & tm_mask) != 0) & ((m & loop_mask) == 0)
    tm_indices = np.flatnonzero(strict_tm)
    if tm_indices.size == 0:
        return m

    collar = max(0, int(min_boundary_dist_aa) - 1)
    near_span = strict_tm.copy()
    for shift in range(1, collar + 1):
        if shift < seq_len:
            near_span[:-shift] |= strict_tm[shift:]
            near_span[shift:] |= strict_tm[:-shift]

    base = m & np.uint16(~ALL_SORTING_MASK & 0xFFFF)
    eligible = (~near_span) & (base == np.uint16(loop_mask))
    if restrict_barrel:
        first_s = int(tm_indices[0])
        last_e = int(tm_indices[-1]) + 1
        in_barrel = np.zeros((seq_len,), dtype=np.bool_)
        in_barrel[first_s:last_e] = True
        eligible &= in_barrel

    if not bool(np.any(eligible)):
        return m
    out = m.copy()
    out[eligible] |= np.uint16(tm_mask)
    return out


def _extract_nterm_orient_targets(
    label_mask_u16: npt.NDArray[np.uint16],
    primary_class: int,
    presence_flags: int,
) -> npt.NDArray[np.int8]:
    """Extracts pre-TM1 strict Inside(0)/Outside(1) targets (-1 ignore) for oriented AlphaTM chains."""
    seq_len = int(label_mask_u16.shape[0])
    targets = np.full((seq_len,), -1, dtype=np.int8)
    if primary_class != int(TopoProteinClass.ALPHA_TM):
        return targets
    if (presence_flags & int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)) == 0:
        return targets
    m = np.asarray(label_mask_u16, dtype=np.uint16)
    strict_tm = np.flatnonzero(
        ((m & np.uint16(ALPHA_TM_MASK)) != 0) & ((m & np.uint16(ALPHA_LOOP_MASK)) == 0)
    )
    first_tm = int(strict_tm[0]) if strict_tm.size > 0 else seq_len
    if first_tm <= 0:
        return targets
    prefix = m[:first_tm]
    in_bit = np.uint16(1 << int(CrfState.INSIDE))
    out_bit = np.uint16(1 << int(CrfState.OUTSIDE))
    targets[:first_tm][prefix == in_bit] = 0
    targets[:first_tm][prefix == out_bit] = 1
    return targets


@dataclass(frozen=True, slots=True)
class PaddedBatch:
    """Contiguous padded batch ready for model forward + fp32 partial-label CRF + LUPI + LOC10/MemAssoc4 heads."""

    features: Tensor  # [B, T_max, F] float32
    label_masks: Tensor  # [B, T_max] int32 (13-bit or 23-bit active CRF masks)
    lengths: Tensor  # [B] int64
    tier_weights: Tensor  # [B] float32
    refs: tuple[ProteinIndexRef, ...]
    gold_cleavage_targets: Tensor  # [B] int64 (-1 if not HAS_GOLD269_CLEAVAGE; else cleavage_pos - 1)
    nterm_orient_targets: Tensor  # [B, T_max] int8 (-1 ignore, 0 strict Inside, 1 strict Outside)
    is_euk: Tensor  # [B] bool
    lupi_dssp_targets: Tensor  # [B, T_max] int64 (-100 ignore, 0..=2)
    lupi_hse_targets: Tensor  # [B, T_max] float32
    lupi_3di_targets: Tensor  # [B, T_max] int64 (-100 ignore, 0..=19)
    lupi_mask: Tensor  # [B, T_max] bool
    lineage_tax6: Tensor  # [B] int64 (0..=5, respects training drop_tax)
    has_topology_crf: Tensor  # [B] bool (False for LOC10-only rows -> skip CRF DP completely!)
    loc10_targets: Tensor  # [B, 10] float32 (multi-hot 0.0/1.0)
    loc10_loss_mask: Tensor  # [B] bool (False on synthetic chimeras & unlabeled rows)
    mem_assoc4_targets: Tensor  # [B, 4] float32 (multi-hot 0.0/1.0)
    mem_assoc4_loss_mask: Tensor  # [B] bool (False on synthetic chimeras & unlabeled rows)


def collate_protein_batch(
    corpus: TopoShardCorpus,
    refs: list[ProteinIndexRef],
    *,
    tier_weights_cfg: TierLossWeights = DEFAULT_TIER_WEIGHTS,
    class_weights_cfg: ClassLossWeights = DEFAULT_CLASS_WEIGHTS,
    regime: ModalityRegime | None = None,
    dropout_cfg: ModalityDropoutConfig | None = None,
    augment_cfg: AugmentConfig | None = None,
    rng: np.random.Generator | None = None,
    adversarial_mask_nterm_3d_aa: int = 0,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
    mask_silver_slab_non_tm: bool = False,
    min_tm_duration_aa: int = 1,
    euk_tm_orientation_weight: float = 1.0,
    active_grammar: CrfGrammar | None = None,
    chimera_tm_pool: Sequence[ProteinIndexRef] | None = None,
) -> PaddedBatch:
    """Materializes a padded batch tensor directly from zero-copy shard views."""
    if not refs:
        raise ValueError("Cannot collate an empty batch")
    _require_pos_float("euk_tm_orientation_weight", euk_tm_orientation_weight)
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    grammar = active_grammar if active_grammar is not None else corpus.grammar

    n_donors = len(chimera_tm_pool) if chimera_tm_pool is not None else 0
    built_items: list[BuiltProteinSample] = []
    for ref in refs:
        donor_ref: ProteinIndexRef | None = None
        if (
            n_donors > 0
            and chimera_tm_pool is not None
            and regime is None
            and augment_cfg is not None
            and augment_cfg.p_chimera > 0.0
            and rng is not None
            and ref.primary_class == int(TopoProteinClass.GLOBULAR)
            and ref.has_topology_crf
        ):
            donor_ref = chimera_tm_pool[int(rng.integers(0, n_donors))]
        built_items.append(
            build_protein_sample_with_targets(
                corpus,
                ref,
                regime=regime,
                dropout_cfg=dropout_cfg,
                augment_cfg=augment_cfg,
                rng=rng,
                adversarial_mask_nterm_3d_aa=adversarial_mask_nterm_3d_aa,
                feature_cfg=feature_cfg,
                mask_slab_channels=mask_slab_channels,
                min_tm_duration_aa=d_min,
                chimera_donor_ref=donor_ref,
            )
        )

    batch_size = len(refs)
    t_max = max(int(item.features.shape[0]) for item in built_items)
    feat_dim = int(built_items[0].features.shape[1])

    feat_buf = np.zeros((batch_size, t_max, feat_dim), dtype=np.float32)
    mask_buf = np.ones((batch_size, t_max), dtype=np.int32)
    lengths_buf = np.empty(batch_size, dtype=np.int64)
    gold_cleave_buf = np.full(batch_size, -1, dtype=np.int64)
    nterm_orient_buf = np.full((batch_size, t_max), -1, dtype=np.int8)
    is_euk_buf = np.zeros((batch_size,), dtype=np.bool_)
    lupi_dssp_buf = np.full((batch_size, t_max), STATE_3DI_IGNORE_INDEX, dtype=np.int64)
    lupi_hse_buf = np.zeros((batch_size, t_max), dtype=np.float32)
    lupi_3di_buf = np.full((batch_size, t_max), STATE_3DI_IGNORE_INDEX, dtype=np.int64)
    lupi_mask_buf = np.zeros((batch_size, t_max), dtype=np.bool_)
    lineage_tax6_buf = np.zeros((batch_size,), dtype=np.int64)
    has_topo_crf_buf = np.zeros((batch_size,), dtype=np.bool_)
    loc10_targets_buf = np.zeros((batch_size, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    loc10_mask_buf = np.zeros((batch_size,), dtype=np.bool_)
    mem4_targets_buf = np.zeros((batch_size, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)
    mem4_mask_buf = np.zeros((batch_size,), dtype=np.bool_)

    tier_lut = tier_weights_cfg.as_array()
    class_lut = class_weights_cfg.as_array()
    weights_buf = np.empty(batch_size, dtype=np.float32)

    gold_flag = int(PresenceFlags.HAS_GOLD269_CLEAVAGE)
    orient_flag = int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)

    for b, (ref, built) in enumerate(zip(refs, built_items, strict=True)):
        seq_len = int(built.features.shape[0])
        feat_buf[b, :seq_len, :] = built.features
        lengths_buf[b] = seq_len
        lupi_dssp_buf[b, :seq_len] = built.dssp_targets
        lupi_hse_buf[b, :seq_len] = built.hse_targets
        lupi_3di_buf[b, :seq_len] = built.state3di_targets
        lupi_mask_buf[b, :seq_len] = built.lupi_mask
        lineage_tax6_buf[b] = built.lineage_tax6
        has_topo_crf_buf[b] = built.has_topology_crf

        if built.has_topology_crf:
            lmask13 = built.label_mask_u16
            eff_primary_cls = built.primary_class
            nterm_orient_buf[b, :seq_len] = _extract_nterm_orient_targets(
                lmask13, eff_primary_cls, built.presence_flags
            )
            if mask_silver_slab_non_tm and not built.is_synthetic_chimera:
                lmask13 = apply_silver_slab_non_tm_mask(lmask13, ref)
            active_mask = prepare_nll_label_masks(
                lmask13,
                primary_class=eff_primary_cls,
                cleavage_pos=built.cleavage_pos,
                presence_flags=built.presence_flags,
                grammar=grammar,
                min_tm_duration_aa=d_min,
            )
            mask_buf[b, :seq_len] = active_mask
            if (built.presence_flags & gold_flag) != 0 and 1 <= built.cleavage_pos <= seq_len:
                gold_cleave_buf[b] = built.cleavage_pos - 1

        if built.loc10_loss_mask:
            loc10_mask_buf[b] = True
            lm = built.loc10_mask
            for c_idx in range(PVTOPO_NUM_LOC_CLASSES):
                if (lm >> c_idx) & 1:
                    loc10_targets_buf[b, c_idx] = 1.0

        if built.mem_assoc4_loss_mask:
            mem4_mask_buf[b] = True
            mm = built.mem_assoc4_mask
            for m_idx in range(PVTOPO_NUM_MEM_ASSOC):
                if (mm >> m_idx) & 1:
                    mem4_targets_buf[b, m_idx] = 1.0

        row_w = float(tier_lut[ref.label_tier] * class_lut[built.primary_class])
        is_euk = ref.coarse_tax == int(CoarseTaxonomy.EUK)
        is_euk_buf[b] = is_euk
        if (
            built.has_topology_crf
            and is_euk
            and built.primary_class == int(TopoProteinClass.ALPHA_TM)
            and (built.presence_flags & orient_flag) != 0
        ):
            row_w *= float(euk_tm_orientation_weight)
        weights_buf[b] = row_w

    return PaddedBatch(
        features=torch.from_numpy(feat_buf),
        label_masks=torch.from_numpy(mask_buf),
        lengths=torch.from_numpy(lengths_buf),
        tier_weights=torch.from_numpy(weights_buf),
        refs=tuple(refs),
        gold_cleavage_targets=torch.from_numpy(gold_cleave_buf),
        nterm_orient_targets=torch.from_numpy(nterm_orient_buf),
        is_euk=torch.from_numpy(is_euk_buf),
        lupi_dssp_targets=torch.from_numpy(lupi_dssp_buf),
        lupi_hse_targets=torch.from_numpy(lupi_hse_buf),
        lupi_3di_targets=torch.from_numpy(lupi_3di_buf),
        lupi_mask=torch.from_numpy(lupi_mask_buf),
        lineage_tax6=torch.from_numpy(lineage_tax6_buf),
        has_topology_crf=torch.from_numpy(has_topo_crf_buf),
        loc10_targets=torch.from_numpy(loc10_targets_buf),
        loc10_loss_mask=torch.from_numpy(loc10_mask_buf),
        mem_assoc4_targets=torch.from_numpy(mem4_targets_buf),
        mem_assoc4_loss_mask=torch.from_numpy(mem4_mask_buf),
    )


class ClusterBalancedEpochSampler:
    """Deterministic <30%-ID cluster-stratified, temperature-balanced, length-bucketed batch sampler.

    Supports both topology CRF rows (HAS_TOPOLOGY_CRF_LABEL == 1) and LOC10-only rows
    (HAS_TOPOLOGY_CRF_LABEL == 0) bucketed into homogeneous LOC10-only batches so training
    skips CRF Forward-Backward DP completely on LOC10-only rows.
    """

    def __init__(
        self,
        train_refs: list[ProteinIndexRef],
        config: SamplerConfig = DEFAULT_SAMPLER_CONFIG,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.seed = seed

        topo_refs = [r for r in train_refs if r.has_topology_crf]
        loc_only_refs = [
            r for r in train_refs if (not r.has_topology_crf) and (r.has_loc10 or r.has_mem_assoc4)
        ]
        self.chimera_tm_pool: tuple[ProteinIndexRef, ...] = tuple(
            r for r in topo_refs if r.primary_class == int(TopoProteinClass.ALPHA_TM)
        )

        by_class_clusters: dict[int, dict[tuple[int, int], list[ProteinIndexRef]]] = {
            int(c): {} for c in TopoProteinClass
        }
        for ref in topo_refs:
            by_class_clusters[ref.primary_class].setdefault(ref.cluster_key, []).append(ref)

        self._class_clusters: dict[int, list[list[ProteinIndexRef]]] = {}
        self._class_cluster_weights: dict[int, npt.NDArray[np.float64]] = {}
        self._class_quotas: dict[int, int] = {}

        raw_weights: dict[int, float] = {}
        curated_tiers = (
            int(LabelSourceTier.GOLD_269),
            int(LabelSourceTier.GOLD_MEMPROTMD),
            int(LabelSourceTier.SILVER_NON_RULE),
        )
        orient_flag = int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)

        for cls_id, cmap in by_class_clusters.items():
            if not cmap:
                continue
            ordered_keys = sorted(cmap.keys())
            cluster_lists = [cmap[k] for k in ordered_keys]
            self._class_clusters[cls_id] = cluster_lists
            cls_weight = float(len(cluster_lists)) ** config.class_temp_alpha
            if cls_id == int(TopoProteinClass.BETA_OMP):
                cls_weight *= config.beta_omp_quota_boost * config.beta_omp_oversample
            elif cls_id == int(TopoProteinClass.TAT):
                cls_weight *= config.tat_quota_boost
            elif cls_id == int(TopoProteinClass.MTP):
                cls_weight *= config.mtp_quota_boost
            raw_weights[cls_id] = cls_weight

            c_weights = np.ones(len(cluster_lists), dtype=np.float64)
            if cls_id == int(TopoProteinClass.ALPHA_TM):
                for idx, members in enumerate(cluster_lists):
                    w = 1.0
                    if any(m.label_tier in curated_tiers for m in members):
                        w *= config.alpha_tm_curated_cluster_boost
                    if any(m.coarse_tax == int(CoarseTaxonomy.EUK) for m in members):
                        w *= config.euk_alpha_tm_cluster_boost
                    if any(
                        m.coarse_tax == int(CoarseTaxonomy.EUK)
                        and (m.presence_flags & orient_flag) != 0
                        for m in members
                    ):
                        w *= config.euk_oriented_alpha_tm_cluster_boost
                    c_weights[idx] = w
            elif cls_id == int(TopoProteinClass.BETA_OMP):
                for idx, members in enumerate(cluster_lists):
                    if any(m.label_tier in curated_tiers for m in members):
                        c_weights[idx] = config.beta_omp_curated_cluster_boost
            elif cls_id == int(TopoProteinClass.TAT):
                for idx, members in enumerate(cluster_lists):
                    if any(m.label_tier in curated_tiers for m in members):
                        c_weights[idx] = config.tat_curated_cluster_boost
            c_weights /= c_weights.sum()
            self._class_cluster_weights[cls_id] = c_weights

        total_w = sum(raw_weights.values())
        if total_w > 0.0:
            allocated = 0
            cls_ids = sorted(raw_weights.keys())
            for cls_id in cls_ids:
                q = max(1, round(config.epoch_samples * (raw_weights[cls_id] / total_w)))
                self._class_quotas[cls_id] = q
                allocated += q
            largest_cls = max(cls_ids, key=lambda c: self._class_quotas[c])
            self._class_quotas[largest_cls] = max(
                1, self._class_quotas[largest_cls] + (config.epoch_samples - allocated)
            )

        # Optional cluster-balanced LOC10-only pool (for PVTSHD04 Arm 2+).
        self._loc_only_clusters: list[list[ProteinIndexRef]] = []
        self._loc_only_cluster_weights: npt.NDArray[np.float64] = np.empty(0, dtype=np.float64)
        if loc_only_refs and config.loc_only_epoch_samples > 0:
            loc_cmap: dict[tuple[int, int], list[ProteinIndexRef]] = {}
            comp_counts = np.zeros(PVTOPO_NUM_LOC_CLASSES, dtype=np.float64)
            for ref in loc_only_refs:
                loc_cmap.setdefault(ref.cluster_key, []).append(ref)
            ordered_loc_keys = sorted(loc_cmap.keys())
            loc_lists = [loc_cmap[k] for k in ordered_loc_keys]
            for members in loc_lists:
                union_mask = 0
                for m in members:
                    union_mask |= m.loc10_mask
                for c_idx in range(PVTOPO_NUM_LOC_CLASSES):
                    if (union_mask >> c_idx) & 1:
                        comp_counts[c_idx] += 1.0
            inv_comp = np.where(comp_counts > 0.0, np.maximum(comp_counts, 1.0) ** (-0.5), 0.0)
            lw = np.ones(len(loc_lists), dtype=np.float64)
            for idx, members in enumerate(loc_lists):
                union_mask = 0
                for m in members:
                    union_mask |= m.loc10_mask
                best_w = 0.0
                for c_idx in range(PVTOPO_NUM_LOC_CLASSES):
                    if (union_mask >> c_idx) & 1:
                        best_w = max(best_w, float(inv_comp[c_idx]))
                lw[idx] = best_w if best_w > 0.0 else 1.0
            lw /= lw.sum()
            self._loc_only_clusters = loc_lists
            self._loc_only_cluster_weights = lw

        if not self._class_clusters and not self._loc_only_clusters:
            raise ValueError("Training set contains zero clusters")

    @property
    def class_quotas(self) -> dict[int, int]:
        return dict(self._class_quotas)

    def _bucket_selected_into_batches(
        self,
        selected: list[ProteinIndexRef],
        rng: np.random.Generator,
    ) -> list[list[ProteinIndexRef]]:
        if not selected:
            return []
        jitter = rng.integers(
            -self.config.length_jitter_aa,
            self.config.length_jitter_aa + 1,
            size=len(selected),
        )
        order = sorted(range(len(selected)), key=lambda i: selected[i].seq_len + int(jitter[i]))
        ordered = [selected[i] for i in order]

        batches: list[list[ProteinIndexRef]] = []
        curr_batch: list[ProteinIndexRef] = []
        curr_max_len = 0
        for ref in ordered:
            next_max = max(curr_max_len, ref.seq_len)
            next_count = len(curr_batch) + 1
            if curr_batch and (
                next_count > self.config.max_batch_size
                or next_count * next_max > self.config.max_tokens_per_batch
            ):
                batches.append(curr_batch)
                curr_batch = [ref]
                curr_max_len = ref.seq_len
            else:
                curr_batch.append(ref)
                curr_max_len = next_max
        if curr_batch:
            batches.append(curr_batch)
        return batches

    def sample_epoch_batches(self, epoch: int) -> list[list[ProteinIndexRef]]:
        """Generates deterministic length-bucketed batches for `epoch` (with homogeneous LOC10-only batches)."""
        rng = np.random.default_rng(self.seed + 1009 * (epoch + 1))
        selected_topo: list[ProteinIndexRef] = []

        for cls_id in sorted(self._class_clusters.keys()):
            clusters = self._class_clusters[cls_id]
            weights = self._class_cluster_weights[cls_id]
            quota = self._class_quotas[cls_id]
            n_clusters = len(clusters)

            if quota <= n_clusters:
                chosen_indices = rng.choice(n_clusters, size=quota, replace=False, p=weights)
            else:
                full_cycles = quota // n_clusters
                rem = quota % n_clusters
                parts = [rng.permutation(n_clusters) for _ in range(full_cycles)]
                if rem > 0:
                    parts.append(rng.choice(n_clusters, size=rem, replace=False, p=weights))
                chosen_indices = np.concatenate(parts)

            for c_idx in chosen_indices:
                members = clusters[int(c_idx)]
                m_idx = int(rng.integers(0, len(members)))
                selected_topo.append(members[m_idx])

        batches = self._bucket_selected_into_batches(selected_topo, rng)

        if self._loc_only_clusters and self.config.loc_only_epoch_samples > 0:
            n_loc = len(self._loc_only_clusters)
            loc_quota = self.config.loc_only_epoch_samples
            if loc_quota <= n_loc:
                chosen_loc = rng.choice(
                    n_loc, size=loc_quota, replace=False, p=self._loc_only_cluster_weights
                )
            else:
                full_cycles = loc_quota // n_loc
                rem = loc_quota % n_loc
                parts = [rng.permutation(n_loc) for _ in range(full_cycles)]
                if rem > 0:
                    parts.append(
                        rng.choice(n_loc, size=rem, replace=False, p=self._loc_only_cluster_weights)
                    )
                chosen_loc = np.concatenate(parts)
            selected_loc: list[ProteinIndexRef] = []
            for c_idx in chosen_loc:
                members = self._loc_only_clusters[int(c_idx)]
                m_idx = int(rng.integers(0, len(members)))
                selected_loc.append(members[m_idx])
            batches.extend(self._bucket_selected_into_batches(selected_loc, rng))

        perm = rng.permutation(len(batches))
        return [batches[int(i)] for i in perm]


def make_eval_batches(
    refs: list[ProteinIndexRef],
    max_tokens_per_batch: int = 16384,
    max_batch_size: int = 32,
) -> list[list[ProteinIndexRef]]:
    """Deterministic length-sorted batching for fast, low-padding Fold-0 evaluation."""
    ordered = sorted(refs, key=lambda r: (r.seq_len, r.shard_idx, r.rec_idx))
    batches: list[list[ProteinIndexRef]] = []
    curr: list[ProteinIndexRef] = []
    curr_max = 0
    for ref in ordered:
        next_max = max(curr_max, ref.seq_len)
        next_n = len(curr) + 1
        if curr and (next_n > max_batch_size or next_n * next_max > max_tokens_per_batch):
            batches.append(curr)
            curr = [ref]
            curr_max = ref.seq_len
        else:
            curr.append(ref)
            curr_max = next_max
    if curr:
        batches.append(curr)
    return batches
