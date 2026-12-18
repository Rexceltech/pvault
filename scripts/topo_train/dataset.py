# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy mmap PVTSHD01 shard loader, integrity verifier, feature builder, and balanced sampler."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .biophys_1d import compute_biophys_1d_features
from .constants import (
    ALL_SORTING_MASK,
    ALL_VALID_CRF_MASK,
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    ALPHA_WILDCARD_MASK,
    BETA_OMP_MASK,
    ClassLossWeights,
    ClusterSourceKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    DEFAULT_CLASS_WEIGHTS,
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_TIER_WEIGHTS,
    FeatureConfig,
    IDX_HAS_MSA,
    LabelSourceTier,
    MSA_PROFILE_CHANNELS,
    ModalityRegime,
    NUM_CV_FOLDS,
    OMP_LOOP_MASK,
    PVTSHD_HEADER_BYTES,
    PVTSHD_NUM_SECTIONS,
    PVTSHD_RECORD_BYTES,
    PVTSHD_SECTION_ALIGN,
    PVTSHD_SECTION_DESC_BYTES,
    PVTSHD_SUPPORTED_FORMATS,
    PVTSHD_V1_VERSION,
    PresenceFlags,
    RAW_TOPO_RECORD_DTYPE,
    SLICE_3D_SLAB_CONF_V2,
    SLICE_3D_SLAB_V2,
    SLICE_MSA,
    STRUCT_3D_CHANNELS_V1,
    STRUCT_3D_CHANNELS_V2,
    SlabSourceKind,
    TierLossWeights,
    TopoProteinClass,
    UNKNOWN_AA_U8,
    UNMAPPED_CLUSTER_ID,
    crc32c,
    feature_layout_for_struct3d_channels,
)
from .crf import CrfGrammar, validate_min_tm_duration_aa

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


@dataclass(frozen=True)
class ModalityDropoutConfig:
    """Structured training-time modality dropout, contiguous 3D span masking & slab dropout."""

    p_drop_msa: float = 0.50
    p_drop_3d: float = 0.50
    p_span_mask_3d: float = 0.30
    p_nterm_mask_3d: float = 0.0
    p_drop_tax: float = 0.10
    p_drop_slab: float = 0.0
    silver_slab_mask_slab_conf_prob: float = 0.0
    nterm_span_min: int = 10
    nterm_span_max: int = 60
    internal_span_min: int = 10
    internal_span_max: int = 80

    def __post_init__(self) -> None:
        _require_prob("p_drop_msa", self.p_drop_msa)
        _require_prob("p_drop_3d", self.p_drop_3d)
        _require_prob("p_span_mask_3d", self.p_span_mask_3d)
        _require_prob("p_nterm_mask_3d", self.p_nterm_mask_3d)
        _require_prob("p_drop_tax", self.p_drop_tax)
        _require_prob("p_drop_slab", self.p_drop_slab)
        _require_prob("silver_slab_mask_slab_conf_prob", self.silver_slab_mask_slab_conf_prob)
        if self.nterm_span_min < 1 or self.nterm_span_min > self.nterm_span_max:
            raise ValueError(
                f"Invalid nterm_span range [{self.nterm_span_min}, {self.nterm_span_max}]"
            )
        if self.internal_span_min < 1 or self.internal_span_min > self.internal_span_max:
            raise ValueError(
                f"Invalid internal_span range [{self.internal_span_min}, {self.internal_span_max}]"
            )


@dataclass(frozen=True)
class SamplerConfig:
    """Cluster-stratified temperature-balanced epoch sampler & token-budgeted batcher."""

    epoch_samples: int = 4096
    class_temp_alpha: float = 0.35
    alpha_tm_curated_cluster_boost: float = 3.0
    euk_oriented_alpha_tm_cluster_boost: float = 1.0
    euk_alpha_tm_cluster_boost: float = 1.0
    beta_omp_curated_cluster_boost: float = 1.0
    tat_curated_cluster_boost: float = 1.0
    beta_omp_quota_boost: float = 1.0
    tat_quota_boost: float = 1.0
    mtp_quota_boost: float = 1.0
    max_tokens_per_batch: int = 12288
    max_batch_size: int = 32
    length_jitter_aa: int = 32

    def __post_init__(self) -> None:
        if self.epoch_samples < 1:
            raise ValueError(f"epoch_samples must be >= 1, got {self.epoch_samples}")
        if not math.isfinite(self.class_temp_alpha) or self.class_temp_alpha < 0.0:
            raise ValueError(f"class_temp_alpha must be finite and >= 0.0, got {self.class_temp_alpha!r}")
        _require_pos_float("alpha_tm_curated_cluster_boost", self.alpha_tm_curated_cluster_boost)
        _require_pos_float(
            "euk_oriented_alpha_tm_cluster_boost", self.euk_oriented_alpha_tm_cluster_boost
        )
        _require_pos_float("euk_alpha_tm_cluster_boost", self.euk_alpha_tm_cluster_boost)
        _require_pos_float("beta_omp_curated_cluster_boost", self.beta_omp_curated_cluster_boost)
        _require_pos_float("tat_curated_cluster_boost", self.tat_curated_cluster_boost)
        _require_pos_float("beta_omp_quota_boost", self.beta_omp_quota_boost)
        _require_pos_float("tat_quota_boost", self.tat_quota_boost)
        _require_pos_float("mtp_quota_boost", self.mtp_quota_boost)
        if self.max_tokens_per_batch < 1 or self.max_batch_size < 1:
            raise ValueError("max_tokens_per_batch and max_batch_size must be >= 1")
        if self.length_jitter_aa < 0:
            raise ValueError(f"length_jitter_aa must be >= 0, got {self.length_jitter_aa}")


@dataclass(frozen=True)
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_alpha_slab_score": self.min_alpha_slab_score,
            "excluded_tiers": sorted(t.display_name for t in self.excluded_tiers),
        }


@dataclass
class MmapTopoShard:
    """Zero-copy read-only mmap view over one validated PVTSHD01 (6-ch) or PVTSHD02 (10-ch) shard."""

    shard_index: int
    path: Path
    _file: Any
    _mmap: mmap.mmap
    records: np.ndarray
    accession_offsets: np.ndarray
    accession_bytes: np.ndarray
    aa_u8: np.ndarray
    label_mask_u16: np.ndarray
    col_flags_u8: np.ndarray
    msa_profile_f32: np.ndarray
    struct_3d_f32: np.ndarray
    format_version: int = PVTSHD_V1_VERSION
    struct3d_channels: int = STRUCT_3D_CHANNELS_V1

    def accession(self, rec_idx: int) -> str:
        s = int(self.accession_offsets[rec_idx])
        e = int(self.accession_offsets[rec_idx + 1])
        return bytes(self.accession_bytes[s:e]).decode("utf-8")

    def close(self) -> None:
        empty = np.empty(0, dtype=np.uint8)
        self.records = empty
        self.accession_offsets = empty
        self.accession_bytes = empty
        self.aa_u8 = empty
        self.label_mask_u16 = empty
        self.col_flags_u8 = empty
        self.msa_profile_f32 = empty
        self.struct_3d_f32 = empty
        if not self._file.closed:
            self._file.close()
        if not self._mmap.closed:
            try:
                self._mmap.close()
            except BufferError:
                pass


def _validate_shard_relational_invariants(
    records: np.ndarray,
    accession_offsets: np.ndarray,
    accession_bytes: np.ndarray,
    aa_u8: np.ndarray,
    label_mask_u16: np.ndarray,
    msa_profile_f32: np.ndarray,
    struct_3d_f32: np.ndarray,
    total_residues: int,
    shard_label: str,
) -> None:
    """Fail-closed relational & numerical bounds check matching Rust PvtshdShardView."""
    if accession_offsets.size == 0 or int(accession_offsets[0]) != 0:
        raise ValueError(f"{shard_label}: accession_offsets[0] must be 0")
    if int(accession_offsets[-1]) != int(accession_bytes.size):
        raise ValueError(f"{shard_label}: accession_offsets[-1] != accession_bytes length")
    if accession_offsets.size > 1 and np.any(accession_offsets[1:] < accession_offsets[:-1]):
        raise ValueError(f"{shard_label}: non-monotonic accession_offsets")

    if records.size > 0:
        seq_lens = records["seq_len"].astype(np.uint64, copy=False)
        if np.any(seq_lens == 0):
            raise ValueError(f"{shard_label}: record has seq_len == 0")
        res_offsets = records["res_offset"]
        if np.any(res_offsets > np.uint64(total_residues)) or np.any(
            seq_lens > (np.uint64(total_residues) - res_offsets)
        ):
            raise ValueError(f"{shard_label}: record res_offset + seq_len exceeds total_residues")

        n_eff = records["n_eff"]
        if not np.all(np.isfinite(n_eff)) or np.any(n_eff < 1.0):
            raise ValueError(f"{shard_label}: non-finite or <1.0 n_eff")
        if not np.all(np.isfinite(records["slab_orientation_score"])):
            raise ValueError(f"{shard_label}: non-finite slab_orientation_score")

        if np.any(records["primary_class"] >= len(TopoProteinClass)):
            raise ValueError(f"{shard_label}: primary_class discriminant out of range")
        if np.any(records["label_tier"] >= len(LabelSourceTier)):
            raise ValueError(f"{shard_label}: label_tier discriminant out of range")
        if np.any(records["coarse_tax"] >= len(CoarseTaxonomy)):
            raise ValueError(f"{shard_label}: coarse_tax discriminant out of range")
        if np.any(records["cv_fold"] >= NUM_CV_FOLDS):
            raise ValueError(f"{shard_label}: cv_fold discriminant out of range")
        if np.any(records["slab_source"] >= len(SlabSourceKind)):
            raise ValueError(f"{shard_label}: slab_source discriminant out of range")
        if np.any(records["cluster_source"] >= len(ClusterSourceKind)):
            raise ValueError(f"{shard_label}: cluster_source discriminant out of range")

        u30_bad = (records["cluster_source"] == ClusterSourceKind.UNIREF30) & (
            records["cluster_id"] == UNMAPPED_CLUSTER_ID
        )
        sp_bad = (records["cluster_source"] == ClusterSourceKind.SPROT2503) & (
            records["sprot_cluster_id"] == UNMAPPED_CLUSTER_ID
        )
        if np.any(u30_bad) or np.any(sp_bad):
            raise ValueError(f"{shard_label}: unmapped cluster_id for mapped cluster_source")

    if total_residues > 0:
        if np.any(aa_u8 > UNKNOWN_AA_U8):
            raise ValueError(f"{shard_label}: aa_u8 contains values > {UNKNOWN_AA_U8}")
        if np.any(label_mask_u16 == 0) or np.any((label_mask_u16 & (~ALL_VALID_CRF_MASK & 0xFFFF)) != 0):
            raise ValueError(f"{shard_label}: invalid label_mask_u16 (zero or bits >= 13 set)")
        if not np.all(np.isfinite(msa_profile_f32)):
            raise ValueError(f"{shard_label}: non-finite value in msa_profile_f32")
        if not np.all(np.isfinite(struct_3d_f32)):
            raise ValueError(f"{shard_label}: non-finite value in struct_3d_f32")


def _parse_mapped_shard(
    path: Path,
    file_obj: Any,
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
                f"(expected PVTSHD01 v1 or PVTSHD02 v2)"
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
                raise ValueError(f"{path.name}: section {idx} range {off}..{end} exceeds {file_size}")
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
        dtype: np.dtype[Any] | type[Any],
        expected_count: int,
        shape: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        off, byte_len, _crc, _es = descs[sec_idx]
        dt = np.dtype(dtype)
        expected_bytes = expected_count * dt.itemsize
        if byte_len != expected_bytes:
            raise ValueError(
                f"{path.name}: section {sec_idx} byte_len {byte_len} != expected {expected_bytes}"
            )
        arr = np.frombuffer(mm, dtype=dt, count=expected_count, offset=off)
        if shape is not None:
            arr = arr.reshape(shape)
        if arr.flags.owndata:
            raise AssertionError(f"{path.name}: section {sec_idx} unexpectedly copied data")
        return arr

    records = _slice_array(0, RAW_TOPO_RECORD_DTYPE, num_records)
    accession_offsets = _slice_array(1, "<u4", num_records + 1)
    acc_byte_len = descs[2][1]
    accession_bytes = _slice_array(2, "u1", acc_byte_len)
    aa_u8 = _slice_array(3, "u1", total_residues)
    label_mask_u16 = _slice_array(4, "<u2", total_residues)
    col_flags_u8 = _slice_array(5, "u1", total_residues)
    msa_profile_f32 = _slice_array(
        6, "<f4", total_residues * MSA_PROFILE_CHANNELS, shape=(total_residues, MSA_PROFILE_CHANNELS)
    )
    struct_3d_f32 = _slice_array(
        7, "<f4", total_residues * expected_s3d_ch, shape=(total_residues, expected_s3d_ch)
    )

    try:
        _validate_shard_relational_invariants(
            records=records,
            accession_offsets=accession_offsets,
            accession_bytes=accession_bytes,
            aa_u8=aa_u8,
            label_mask_u16=label_mask_u16,
            msa_profile_f32=msa_profile_f32,
            struct_3d_f32=struct_3d_f32,
            total_residues=total_residues,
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
    """Opens and strictly validates a single PVTSHD01 shard via zero-copy mmap + np.frombuffer."""
    file_obj = open(path, "rb")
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
            try:
                mm.close()
            except BufferError:
                pass
        raise


@dataclass(frozen=True)
class ProteinIndexRef:
    """Compact flat reference to one protein inside a loaded PVTSHD01 shard corpus."""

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


def filter_train_refs(
    train_refs: list[ProteinIndexRef],
    cfg: TrainFilterConfig,
) -> tuple[list[ProteinIndexRef], dict[str, Any]]:
    """Filters training-split refs only; NEVER invoke on validation Fold-0 refs."""
    excluded_tier_ints = {int(t) for t in cfg.excluded_tiers}
    dropped_alpha_slab_score = 0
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
        kept.append(ref)

    if not kept:
        raise ValueError(
            f"TrainFilterConfig ({cfg.to_dict()}) filtered out all {len(train_refs)} training proteins"
        )

    surviving_by_class: dict[str, int] = {c.display_name: 0 for c in TopoProteinClass}
    for ref in kept:
        surviving_by_class[TopoProteinClass(ref.primary_class).display_name] += 1

    stats = {
        "input_train_proteins": len(train_refs),
        "kept_train_proteins": len(kept),
        "dropped_total": len(train_refs) - len(kept),
        "dropped_alpha_slab_score": dropped_alpha_slab_score,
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
    """Deterministic permutation-invariant 5-fold assignment over transitive (u30, sprot, seq_hash64) closure.

    Matches Rust pvault_topo_train::folds::assign_cluster_stratified_folds exactly.
    Returns (fold_ids, component_canonical_keys).
    """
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

    # Canonical key order matching Rust CanonicalClusterKey Ord: UniRef30 < Sprot2503 < Singleton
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


def canonical_cluster_key_from_record(rec: Any) -> tuple[int, int]:
    """Extracts the canonical <30%-ID cluster key matching Rust CanonicalClusterKey."""
    src = int(rec["cluster_source"])
    if src == ClusterSourceKind.UNIREF30:
        return (src, int(rec["cluster_id"]))
    if src == ClusterSourceKind.SPROT2503:
        return (src, int(rec["sprot_cluster_id"]))
    return (ClusterSourceKind.SINGLETON_HASH, int(rec["seq_hash64"]))


class TopoShardCorpus:
    """Zero-copy mmap corpus spanning manifest.json and all PVTSHD01 (6-ch) or PVTSHD02 (10-ch) shards."""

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

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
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
                    self.refs.append(
                        ProteinIndexRef(
                            shard_idx=s_idx,
                            rec_idx=r_idx,
                            seq_len=int(rec["seq_len"]),
                            primary_class=int(rec["primary_class"]),
                            label_tier=int(rec["label_tier"]),
                            coarse_tax=int(rec["coarse_tax"]),
                            cv_fold=int(rec["cv_fold"]),
                            presence_flags=int(rec["presence_flags"]),
                            cleavage_pos=int(rec["cleavage_pos"]),
                            seq_hash64=int(rec["seq_hash64"]),
                            cluster_key=canonical_cluster_key_from_record(rec),
                            u30_cid=None if u30_raw == UNMAPPED_CLUSTER_ID else u30_raw,
                            sprot_cid=None if sp_raw == UNMAPPED_CLUSTER_ID else sp_raw,
                            slab_orientation_score=float(rec["slab_orientation_score"]),
                        )
                    )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for shard in self.shards:
            shard.close()
        self.shards.clear()

    def __enter__(self) -> TopoShardCorpus:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def split_train_val(
        self,
        val_fold: int = 0,
        *,
        recompute_transitive_folds: bool = False,
    ) -> tuple[list[ProteinIndexRef], list[ProteinIndexRef]]:
        """Partitions corpus into train_folds and val_fold while asserting 0 overlap across
        cluster_key, u30_cid, sprot_cid, and seq_hash64."""
        if val_fold < 0 or val_fold >= NUM_CV_FOLDS:
            raise ValueError(f"val_fold must be in 0..{NUM_CV_FOLDS - 1}, got {val_fold}")

        if recompute_transitive_folds:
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
                )
                for r, tf, tk in zip(self.refs, t_folds, t_keys)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def compute_length_invariant_pos_features(seq_len: int) -> np.ndarray:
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
    s3d_out: np.ndarray,
    rng: np.random.Generator,
    cfg: ModalityDropoutConfig,
) -> None:
    """Zeros a class-independent contiguous N-terminal 3D span 0..U[min, max] in-place."""
    seq_len = int(s3d_out.shape[0])
    if seq_len <= 2:
        return
    hi = min(cfg.nterm_span_max, seq_len - 1)
    lo = min(cfg.nterm_span_min, hi)
    width = int(rng.integers(lo, hi + 1))
    s3d_out[:width, :] = 0.0


def apply_contiguous_3d_span_mask(
    s3d_out: np.ndarray,
    rng: np.random.Generator,
    cfg: ModalityDropoutConfig,
    *,
    include_nterm: bool = True,
) -> None:
    """Zeros a class-independent contiguous N-term, C-term, or internal 3D span in-place."""
    seq_len = int(s3d_out.shape[0])
    if seq_len <= 2:
        return
    mode = int(rng.integers(0, 3)) if include_nterm else int(rng.integers(1, 3))
    if mode == 0:
        apply_nterm_3d_prefix_mask(s3d_out, rng, cfg)
    elif mode == 1:
        hi = min(cfg.nterm_span_max, seq_len - 1)
        lo = min(cfg.nterm_span_min, hi)
        width = int(rng.integers(lo, hi + 1))
        s3d_out[seq_len - width :, :] = 0.0
    else:
        hi = min(cfg.internal_span_max, seq_len - 1)
        lo = min(cfg.internal_span_min, hi)
        width = int(rng.integers(lo, hi + 1))
        max_start = seq_len - width
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        s3d_out[start : start + width, :] = 0.0


def build_protein_feature_array(
    corpus: TopoShardCorpus,
    ref: ProteinIndexRef,
    *,
    regime: ModalityRegime | None = None,
    dropout_cfg: ModalityDropoutConfig | None = None,
    rng: np.random.Generator | None = None,
    adversarial_mask_nterm_3d_aa: int = 0,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Constructs [L, 59|63|77|81] float32 features and [L] uint16 CRF masks."""
    aa_u8, label_mask_u16, col_flags_u8, msa_f32, s3d_f32 = corpus.slice_protein_views(ref)
    seq_len = ref.seq_len
    feat_dim, effective_s3d, slice_3d, slice_tax, slice_pos, slice_biophys = (
        feature_cfg.resolve_for_shard_channels(corpus.struct3d_channels)
    )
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
        span_mask_3d = (
            use_3d
            and dropout_cfg.p_span_mask_3d > 0.0
            and bool(rng.random() < dropout_cfg.p_span_mask_3d)
        )
        # Strictly gated on resolved effective_s3d == 10 (never aliases SLICE_TAX when effective_s3d == 6).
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
        span_mask_3d = False
        drop_slab = False
        mask_silver_slab_conf = False

    # 2. 22-ch MSA + 1-ch has_msa_col
    if use_msa:
        has_msa = ((col_flags_u8 & int(ColFlags.HAS_MSA_COL)) != 0).astype(np.float32)
        feats[:, SLICE_MSA] = msa_f32 * has_msa[:, None]
        feats[:, IDX_HAS_MSA] = has_msa

    # 3. 6-ch (v1 / slab-disabled) or 10-ch (v2 slab-enabled) 3D (channel 5 is has_3d_col)
    if use_3d:
        has_3d = ((col_flags_u8 & int(ColFlags.HAS_3D_COL)) != 0).astype(np.float32)
        feats[:, slice_3d] = s3d_f32[:, :effective_s3d] * has_3d[:, None]
        if nterm_mask_3d and dropout_cfg is not None and rng is not None:
            apply_nterm_3d_prefix_mask(feats[:, slice_3d], rng, dropout_cfg)
        if span_mask_3d and dropout_cfg is not None and rng is not None:
            apply_contiguous_3d_span_mask(
                feats[:, slice_3d],
                rng,
                dropout_cfg,
                include_nterm=(dropout_cfg.p_nterm_mask_3d == 0.0),
            )
        if adversarial_mask_nterm_3d_aa > 0:
            k = min(adversarial_mask_nterm_3d_aa, seq_len)
            feats[:k, slice_3d] = 0.0
        # Anti-circularity slab dropout / diagnostic eval masking strictly when effective_s3d == 10.
        if has_slab_layout:
            if drop_slab or mask_slab_channels:
                feats[:, SLICE_3D_SLAB_V2] = 0.0
            elif mask_silver_slab_conf:
                feats[:, SLICE_3D_SLAB_CONF_V2] = 0.0

    # 4. 4-ch coarse taxonomy one-hot
    tax_code = int(CoarseTaxonomy.UNKNOWN) if drop_tax else ref.coarse_tax
    feats[:, slice_tax.start + tax_code] = 1.0

    # 5. 5-ch length-invariant N/C-terminal positional encodings
    feats[:, slice_pos] = compute_length_invariant_pos_features(seq_len)

    # 6. Optional 18-ch deterministic pure-Rust-portable 1D biophysical channels at tail
    if slice_biophys is not None:
        feats[:, slice_biophys] = compute_biophys_1d_features(aa_u8)
    return feats, label_mask_u16


def apply_silver_slab_non_tm_mask(
    label_mask_u16: np.ndarray,
    ref: ProteinIndexRef,
    *,
    min_boundary_dist_aa: int = 3,
) -> np.ndarray:
    """Applies topology-disjoint partial-label widening on SilverSlab3d non-TM regions (D4 P2-3).

    - Gold269 / SilverNonRule / non-membrane records are returned untouched.
    - SilverSlab3d AlphaTM: unannotated non-TM residues >= min_boundary_dist_aa away from detected
      TM boundaries widen to ALPHA_WILDCARD_MASK (preserving sorting bits, never adding BetaOmp).
    - SilverSlab3d BetaOMP: unannotated non-strand residues inside the barrel domain
      [first_strand_start .. last_strand_end) >= min_boundary_dist_aa from detected strands widen
      to OMP_WILDCARD_MASK (preserving soluble outer domains and sorting bits, never adding AlphaTM).
    - 100% idempotent when applied to already-masked v3 shards.
    """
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


def verify_mask_satisfiable_with_min_tm_duration(
    label_mask_u16: np.ndarray,
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> bool:
    """Verifies that label_mask_u16 admits >= 1 legal start-to-end path under duration D."""
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    masks = [int(v) for v in np.asarray(label_mask_u16, dtype=np.uint16).tolist()]
    if not masks:
        return False
    first = masks[0]
    if first == 0 or (first & ~ALL_VALID_CRF_MASK) != 0:
        return False
    if d_min == 1:
        reach = first & grammar.legal_start_mask
        if reach == 0:
            return False
        for m in masks[1:]:
            if m == 0 or (m & ~ALL_VALID_CRF_MASK) != 0:
                return False
            nxt = 0
            for u, adj in enumerate(grammar.next_state_masks):
                if (reach >> u) & 1:
                    nxt |= adj
            reach = nxt & m
            if reach == 0:
                return False
        return (reach & grammar.legal_end_mask) != 0

    tm9_bit = 1 << int(CrfState.ALPHA_TM_IN_TO_OUT)
    tm10_bit = 1 << int(CrfState.ALPHA_TM_OUT_TO_IN)
    alpha_tm_bits = tm9_bit | tm10_bit
    start_allowed = first & grammar.legal_start_mask
    reach_non_tm = start_allowed & ~alpha_tm_bits
    reach_tm9 = 1 if (start_allowed & tm9_bit) else 0
    reach_tm10 = 1 if (start_allowed & tm10_bit) else 0
    if reach_non_tm == 0 and reach_tm9 == 0 and reach_tm10 == 0:
        return False

    full_bit = 1 << (d_min - 1)
    step_mask = (1 << d_min) - 1
    next_masks = grammar.next_state_masks
    for m in masks[1:]:
        if m == 0 or (m & ~ALL_VALID_CRF_MASK) != 0:
            return False
        tm9_c = (reach_tm9 & full_bit) != 0
        tm10_c = (reach_tm10 & full_bit) != 0
        eff_prev = reach_non_tm | (tm9_bit if tm9_c else 0) | (tm10_bit if tm10_c else 0)
        next_from_base = 0
        next_from_non_tm = 0
        for u, adj in enumerate(next_masks):
            b = 1 << u
            if eff_prev & b:
                next_from_base |= adj
            if reach_non_tm & b:
                next_from_non_tm |= adj
        next_non_tm = next_from_base & ~alpha_tm_bits & m
        next_tm9 = ((reach_tm9 << 1) & step_mask) | (full_bit if tm9_c else 0)
        if next_from_non_tm & tm9_bit:
            next_tm9 |= 1
        if (m & tm9_bit) == 0:
            next_tm9 = 0
        next_tm10 = ((reach_tm10 << 1) & step_mask) | (full_bit if tm10_c else 0)
        if next_from_non_tm & tm10_bit:
            next_tm10 |= 1
        if (m & tm10_bit) == 0:
            next_tm10 = 0
        reach_non_tm, reach_tm9, reach_tm10 = next_non_tm, next_tm9, next_tm10
        if reach_non_tm == 0 and reach_tm9 == 0 and reach_tm10 == 0:
            return False

    eff_end = (
        reach_non_tm
        | (tm9_bit if (reach_tm9 & full_bit) else 0)
        | (tm10_bit if (reach_tm10 & full_bit) else 0)
    )
    return (eff_end & grammar.legal_end_mask) != 0


def ensure_mask_satisfiable_for_min_tm_duration(
    label_mask_u16: np.ndarray,
    primary_class: int,
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> np.ndarray:
    """Deterministic multi-step AlphaTM duration-satisfiability relaxation for training & OOF NLL."""
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    m = np.asarray(label_mask_u16, dtype=np.uint16)
    if d_min == 1 or primary_class != int(TopoProteinClass.ALPHA_TM):
        return m
    if verify_mask_satisfiable_with_min_tm_duration(m, grammar, d_min):
        return m

    out = m.copy()
    seq_len = int(out.shape[0])
    if seq_len < d_min:
        # Degenerate < D synthetic sequence: widen AlphaTM positions so NLL never crashes.
        out[(out & np.uint16(ALPHA_TM_MASK)) != 0] |= np.uint16(ALPHA_WILDCARD_MASK)
        return out

    def _is_strict_tm(val: int) -> bool:
        return (val & ALPHA_TM_MASK) != 0 and (val & ALPHA_LOOP_MASK) == 0

    def _is_junction(val: int) -> bool:
        return (val & ALPHA_TM_MASK) != 0 and (val & ALPHA_LOOP_MASK) != 0

    runs: list[tuple[int, int]] = []
    i = 0
    while i < seq_len:
        if _is_strict_tm(int(out[i])):
            s = i
            while i < seq_len and _is_strict_tm(int(out[i])):
                i += 1
            runs.append((s, i))
        else:
            i += 1

    # Pass 1: asymmetric outward collar expansion for short or junction-adjacent runs.
    for s, e in runs:
        run_len = e - s
        touches_j = (s > 0 and _is_junction(int(out[s - 1]))) or (
            e < seq_len and _is_junction(int(out[e]))
        )
        needed = d_min + 1 if touches_j else d_min
        if run_len >= needed:
            continue
        deficit = needed - run_len
        left_avail = s
        right_avail = seq_len - e
        left_take = min(deficit // 2, left_avail)
        right_take = min(deficit - left_take, right_avail)
        if left_take + right_take < deficit:
            left_take = min(deficit - right_take, left_avail)
        if left_take > 0:
            out[s - left_take : s] |= np.uint16(ALPHA_WILDCARD_MASK)
        if right_take > 0:
            out[e : e + right_take] |= np.uint16(ALPHA_WILDCARD_MASK)

    if verify_mask_satisfiable_with_min_tm_duration(out, grammar, d_min):
        return out

    # Pass 2: widen remaining short/junction runs themselves (topology-disjoint ALPHA_WILDCARD_MASK).
    for s, e in runs:
        run_len = e - s
        touches_j = (s > 0 and _is_junction(int(out[s - 1]))) or (
            e < seq_len and _is_junction(int(out[e]))
        )
        if run_len < d_min or (touches_j and run_len <= d_min + 1):
            out[s:e] |= np.uint16(ALPHA_WILDCARD_MASK)
    if verify_mask_satisfiable_with_min_tm_duration(out, grammar, d_min):
        return out

    # Pass 3: final safety net on conflicting oriented labels (never adds BetaOmp).
    out |= np.uint16(ALPHA_WILDCARD_MASK)
    return out


def _extract_nterm_orient_targets(
    label_mask_u16: np.ndarray,
    ref: ProteinIndexRef,
) -> np.ndarray:
    """Extracts pre-TM1 strict Inside(0)/Outside(1) targets (-1 ignore) for oriented AlphaTM chains."""
    seq_len = ref.seq_len
    targets = np.full((seq_len,), -1, dtype=np.int8)
    if ref.primary_class != int(TopoProteinClass.ALPHA_TM):
        return targets
    if (ref.presence_flags & int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)) == 0:
        return targets
    m = np.asarray(label_mask_u16, dtype=np.uint16)
    strict_tm = np.flatnonzero(((m & np.uint16(ALPHA_TM_MASK)) != 0) & ((m & np.uint16(ALPHA_LOOP_MASK)) == 0))
    first_tm = int(strict_tm[0]) if strict_tm.size > 0 else seq_len
    if first_tm <= 0:
        return targets
    prefix = m[:first_tm]
    in_bit = np.uint16(1 << int(CrfState.INSIDE))
    out_bit = np.uint16(1 << int(CrfState.OUTSIDE))
    targets[:first_tm][prefix == in_bit] = 0
    targets[:first_tm][prefix == out_bit] = 1
    return targets


@dataclass(frozen=True)
class PaddedBatch:
    """Contiguous padded batch ready for model forward + fp32 partial-label CRF."""

    features: Tensor  # [B, T_max, 59 | 63 | 77 | 81] float32
    label_masks: Tensor  # [B, T_max] int32
    lengths: Tensor  # [B] int64
    tier_weights: Tensor  # [B] float32
    refs: tuple[ProteinIndexRef, ...]
    gold_cleavage_targets: Tensor  # [B] int64 (-1 if not HAS_GOLD269_CLEAVAGE; else cleavage_pos - 1)
    nterm_orient_targets: Tensor  # [B, T_max] int8 (-1 ignore, 0 strict Inside, 1 strict Outside)
    is_euk: Tensor  # [B] bool


def collate_protein_batch(
    corpus: TopoShardCorpus,
    refs: list[ProteinIndexRef],
    *,
    tier_weights_cfg: TierLossWeights = DEFAULT_TIER_WEIGHTS,
    class_weights_cfg: ClassLossWeights = DEFAULT_CLASS_WEIGHTS,
    regime: ModalityRegime | None = None,
    dropout_cfg: ModalityDropoutConfig | None = None,
    rng: np.random.Generator | None = None,
    adversarial_mask_nterm_3d_aa: int = 0,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
    mask_silver_slab_non_tm: bool = False,
    min_tm_duration_aa: int = 1,
    euk_tm_orientation_weight: float = 1.0,
) -> PaddedBatch:
    """Materializes a padded batch tensor directly from zero-copy shard views."""
    if not refs:
        raise ValueError("Cannot collate an empty batch")
    _require_pos_float("euk_tm_orientation_weight", euk_tm_orientation_weight)
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    batch_size = len(refs)
    t_max = max(r.seq_len for r in refs)
    feat_dim = feature_cfg.resolve_for_shard_channels(corpus.struct3d_channels)[0]
    feat_buf = np.zeros((batch_size, t_max, feat_dim), dtype=np.float32)
    mask_buf = np.ones((batch_size, t_max), dtype=np.int32)  # safe dummy pad mask (Inside=1)
    lengths_buf = np.empty(batch_size, dtype=np.int64)
    gold_cleave_buf = np.full(batch_size, -1, dtype=np.int64)
    nterm_orient_buf = np.full((batch_size, t_max), -1, dtype=np.int8)
    is_euk_buf = np.zeros((batch_size,), dtype=np.bool_)
    tier_lut = tier_weights_cfg.as_array()
    class_lut = class_weights_cfg.as_array()
    weights_buf = np.empty(batch_size, dtype=np.float32)

    gold_flag = int(PresenceFlags.HAS_GOLD269_CLEAVAGE)
    orient_flag = int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)
    for b, ref in enumerate(refs):
        feats, lmask = build_protein_feature_array(
            corpus,
            ref,
            regime=regime,
            dropout_cfg=dropout_cfg,
            rng=rng,
            adversarial_mask_nterm_3d_aa=adversarial_mask_nterm_3d_aa,
            feature_cfg=feature_cfg,
            mask_slab_channels=mask_slab_channels,
        )
        seq_len = ref.seq_len
        nterm_orient_buf[b, :seq_len] = _extract_nterm_orient_targets(lmask, ref)
        if mask_silver_slab_non_tm:
            lmask = apply_silver_slab_non_tm_mask(lmask, ref)
        if d_min > 1:
            lmask = ensure_mask_satisfiable_for_min_tm_duration(
                lmask, ref.primary_class, corpus.grammar, d_min
            )
        feat_buf[b, :seq_len, :] = feats
        mask_buf[b, :seq_len] = lmask.astype(np.int32, copy=False)
        lengths_buf[b] = seq_len
        row_w = float(tier_lut[ref.label_tier] * class_lut[ref.primary_class])
        is_euk = ref.coarse_tax == int(CoarseTaxonomy.EUK)
        is_euk_buf[b] = is_euk
        if (
            is_euk
            and ref.primary_class == int(TopoProteinClass.ALPHA_TM)
            and (ref.presence_flags & orient_flag) != 0
        ):
            row_w *= float(euk_tm_orientation_weight)
        weights_buf[b] = row_w
        if (ref.presence_flags & gold_flag) != 0 and 1 <= ref.cleavage_pos <= seq_len:
            gold_cleave_buf[b] = ref.cleavage_pos - 1

    return PaddedBatch(
        features=torch.from_numpy(feat_buf),
        label_masks=torch.from_numpy(mask_buf),
        lengths=torch.from_numpy(lengths_buf),
        tier_weights=torch.from_numpy(weights_buf),
        refs=tuple(refs),
        gold_cleavage_targets=torch.from_numpy(gold_cleave_buf),
        nterm_orient_targets=torch.from_numpy(nterm_orient_buf),
        is_euk=torch.from_numpy(is_euk_buf),
    )


class ClusterBalancedEpochSampler:
    """Deterministic <30%-ID cluster-stratified, temperature-balanced, length-bucketed batch sampler."""

    def __init__(
        self,
        train_refs: list[ProteinIndexRef],
        config: SamplerConfig = SamplerConfig(),
        seed: int = 42,
    ) -> None:
        self.config = config
        self.seed = seed

        # Group members by (primary_class, cluster_key).
        by_class_clusters: dict[int, dict[tuple[int, int], list[ProteinIndexRef]]] = {
            int(c): {} for c in TopoProteinClass
        }
        for ref in train_refs:
            by_class_clusters[ref.primary_class].setdefault(ref.cluster_key, []).append(ref)

        self._class_clusters: dict[int, list[list[ProteinIndexRef]]] = {}
        self._class_cluster_weights: dict[int, np.ndarray] = {}
        self._class_quotas: dict[int, int] = {}

        raw_weights: dict[int, float] = {}
        for cls_id, cmap in by_class_clusters.items():
            if not cmap:
                continue
            # Sort deterministically by cluster_key so sampling is permutation-invariant.
            ordered_keys = sorted(cmap.keys())
            cluster_lists = [cmap[k] for k in ordered_keys]
            self._class_clusters[cls_id] = cluster_lists
            cls_weight = float(len(cluster_lists)) ** config.class_temp_alpha
            if cls_id == int(TopoProteinClass.BETA_OMP):
                cls_weight *= config.beta_omp_quota_boost
            elif cls_id == int(TopoProteinClass.TAT):
                cls_weight *= config.tat_quota_boost
            elif cls_id == int(TopoProteinClass.MTP):
                cls_weight *= config.mtp_quota_boost
            raw_weights[cls_id] = cls_weight

            # Within-class cluster weighting: boost curated Gold269/SilverNonRule & eukaryotic oriented AlphaTM.
            c_weights = np.ones(len(cluster_lists), dtype=np.float64)
            curated_tiers = (int(LabelSourceTier.GOLD_269), int(LabelSourceTier.SILVER_NON_RULE))
            orient_flag = int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)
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
        if total_w <= 0.0:
            raise ValueError("Training set contains zero clusters")

        allocated = 0
        cls_ids = sorted(raw_weights.keys())
        for cls_id in cls_ids:
            q = max(1, int(round(config.epoch_samples * (raw_weights[cls_id] / total_w))))
            self._class_quotas[cls_id] = q
            allocated += q
        # Adjust largest class by rounding remainder so epoch sample count is exact.
        largest_cls = max(cls_ids, key=lambda c: self._class_quotas[c])
        self._class_quotas[largest_cls] = max(1, self._class_quotas[largest_cls] + (config.epoch_samples - allocated))

    @property
    def class_quotas(self) -> dict[int, int]:
        return dict(self._class_quotas)

    def sample_epoch_batches(self, epoch: int) -> list[list[ProteinIndexRef]]:
        """Generates deterministic length-bucketed batches for `epoch`."""
        rng = np.random.default_rng(self.seed + 1009 * (epoch + 1))
        selected: list[ProteinIndexRef] = []

        for cls_id in sorted(self._class_clusters.keys()):
            clusters = self._class_clusters[cls_id]
            weights = self._class_cluster_weights[cls_id]
            quota = self._class_quotas[cls_id]
            n_clusters = len(clusters)

            if quota <= n_clusters:
                chosen_indices = rng.choice(n_clusters, size=quota, replace=False, p=weights)
            else:
                # Guarantee every cluster in small classes appears before weighted top-up.
                full_cycles = quota // n_clusters
                rem = quota % n_clusters
                parts = [rng.permutation(n_clusters) for _ in range(full_cycles)]
                if rem > 0:
                    parts.append(rng.choice(n_clusters, size=rem, replace=False, p=weights))
                chosen_indices = np.concatenate(parts)

            for c_idx in chosen_indices:
                members = clusters[int(c_idx)]
                m_idx = int(rng.integers(0, len(members)))
                selected.append(members[m_idx])

        # Length-bucketed dynamic batching with jitter to minimize padding waste (< 15%) and cap RAM.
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

        # Shuffle batch presentation order so gradients see mixed lengths across each epoch.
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
