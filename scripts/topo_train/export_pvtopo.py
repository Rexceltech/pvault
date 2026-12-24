# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy 64B-aligned PVTOPO05 (512 B header) binary exporter, mmap reader, pure-NumPy verifier, and golden parity fixture generator.

Module top-level imports strictly avoid PyTorch so MmapPvtopoModel, build_features_numpy,
and numpy_infer_pvtopo execute as a standalone pure-NumPy zero-PyTorch reference matching Rust.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import mmap
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .biophys_1d import compute_biophys_1d_features, compute_pssm_profile_features
from .constants import (
    FEATURE_DIM_V5,
    IDX_HAS_MSA,
    LATENT23_TO_STATE18,
    LINEAGE_TAX6_CHANNELS,
    LOC10_TAX_MASK,
    MSA_PROFILE_CHANNELS,
    NUM_AA_TOKENS,
    NUM_CRF_STATES,
    NUM_CS_STATES,
    NUM_LATENT_CRF_STATES,
    NUM_STATE18_STATES,
    PVTOPO05_HEADER_FORMAT,
    PVTOPO05_HEADER_STRUCT,
    PVTOPO_ALIGN,
    PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    PVTOPO_FLAG_LOC10_GLOBAL_CTX,
    PVTOPO_HEADER_BYTES,
    PVTOPO_HEADER_CRC_END,
    PVTOPO_HEADER_CRC_OFFSET,
    PVTOPO_LOC_MOTIF_THRESHOLD,
    PVTOPO_MAGIC,
    PVTOPO_MAX_BIGRU_HIDDEN,
    PVTOPO_MAX_BLOCKS,
    PVTOPO_MAX_CHANNELS,
    PVTOPO_MAX_MEMBERS,
    PVTOPO_MAX_MIN_TM_DURATION_AA,
    PVTOPO_MOTIF_WINDOW_AA,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    PVTOPO_TEMP_MAX,
    PVTOPO_TEMP_MIN,
    PVTOPO_V5_CANONICAL_FLAGS,
    PVTOPO_V5_VALID_FLAGS_MASK,
    PVTOPO_VERSION_V5,
    PVTOPO_WEIGHT_DTYPE_F32,
    SLICE_3D_V5,
    SLICE_BIOPHYS_V5,
    SLICE_MSA,
    SLICE_POS_V5,
    SLICE_PSSM_V5,
    SLICE_TAX6_V5,
    SORTING_STATE_TO_CLASS,
    STATE18_CS_INDICES,
    STATE18_LEGAL_END_MASK,
    STATE18_LEGAL_START_MASK,
    STATE18_NEXT_STATE_MASKS,
    STATE18_TO_CANON13,
    STRUCT_3D_CHANNELS_V4,
    UNKNOWN_AA_U8,
    V5_FEATURE_CONFIG,
    ColFlags,
    CrfState,
    LatentCrfState,
    LineageTax6,
    ModalityRegime,
    PvtopoArchId,
    State18,
    TopoProteinClass,
    crc32c,
    neff_to_confidence,
)

# Verify byte-exact 512 B (8 x 64 B) header size (matches Rust #[repr(C, align(64))] RawPvTopo5Header).
assert struct.calcsize(PVTOPO05_HEADER_FORMAT) == PVTOPO_HEADER_BYTES == 512

_ZERO_RESERVED_48 = b"\x00" * 48

# Canonical 23-state Latent Region Sub-State CRF grammar constants (pure-NumPy, zero-PyTorch).
_CANONICAL_LATENT23_START_MASK = 2_658_815  # 0x2891FF
_CANONICAL_LATENT23_END_MASK = 255  # 0x0000FF
_CANONICAL_LATENT23_NEXT_STATE_MASKS: tuple[int, ...] = (
    17,
    34,
    68,
    136,
    18,
    33,
    72,
    132,
    768,
    1536,
    3072,
    102,
    12288,
    24576,
    2,
    98304,
    196608,
    393216,
    2,
    1572864,
    51,
    6291456,
    51,
)
assert len(_CANONICAL_LATENT23_NEXT_STATE_MASKS) == NUM_LATENT_CRF_STATES

_LATENT_ALPHA_TM_IN_TO_OUT = int(LatentCrfState.ALPHA_TM_IN_TO_OUT)
_LATENT_ALPHA_TM_OUT_TO_IN = int(LatentCrfState.ALPHA_TM_OUT_TO_IN)
_LATENT_BETA_OMP_IN_TO_OUT = int(LatentCrfState.BETA_OMP_IN_TO_OUT)
_LATENT_BETA_OMP_OUT_TO_IN = int(LatentCrfState.BETA_OMP_OUT_TO_IN)

_NEG_INF_F32 = np.float32(-1.0e30)
_POSTERIOR_LOG_FLOOR_F32 = np.float32(1.0e-30)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_VEC_ERF = np.frompyfunc(math.erf, 1, 1)

_CANON_ALPHA_TM_STATES = frozenset(
    {int(CrfState.ALPHA_TM_IN_TO_OUT), int(CrfState.ALPHA_TM_OUT_TO_IN)}
)
_CANON_BETA_OMP_STATES = frozenset(
    {int(CrfState.BETA_OMP_IN_TO_OUT), int(CrfState.BETA_OMP_OUT_TO_IN)}
)
_CANON_SORTING_STATES = frozenset(int(s) for s in SORTING_STATE_TO_CLASS)

_DEFAULT_CRF_TEMPS: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
_DEFAULT_LOC10_TEMPS: tuple[tuple[float, ...], ...] = tuple(
    tuple(1.0 for _ in range(PVTOPO_NUM_LOC_CLASSES)) for _ in range(4)
)
_DEFAULT_MEMASSOC4_TEMPS: tuple[tuple[float, ...], ...] = tuple(
    tuple(1.0 for _ in range(PVTOPO_NUM_MEM_ASSOC)) for _ in range(4)
)


def align64(byte_len: int) -> int:
    """Rounds byte_len up to the next 64-byte cache-line boundary."""
    return ((byte_len + PVTOPO_ALIGN - 1) // PVTOPO_ALIGN) * PVTOPO_ALIGN


def _tensor_specs_for_v5(
    *,
    input_dim: int,
    channels: int,
    stem_k1: int,
    stem_k2: int,
    kernel_size: int,
    num_blocks: int,
    expand_ratio: int,
    num_states: int,
    num_loc_classes: int,
    num_mem_assoc: int,
    global_ctx_block_mask: int,
    global_ctx_bottleneck: int,
    bigru_hidden: int,
    loc_head_bottleneck: int,
    use_loc_global_ctx: bool = False,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Canonical ordered tensor (name, shape) spec for one 64B-aligned PVTOPO05 member."""
    half = channels // 2
    half_c_blocks = half // 16
    c_blocks = channels // 16
    exp_channels = channels * expand_ratio
    exp_blocks = exp_channels // 16
    bn = global_ctx_bottleneck
    trunk_dim = 2 * bigru_hidden if bigru_hidden > 0 else channels

    specs: list[tuple[str, tuple[int, ...]]] = [
        ("stem_k3.weight", (stem_k1, half_c_blocks, input_dim, 16)),
        ("stem_k3.bias", (half,)),
        ("stem_k9.weight", (stem_k2, half_c_blocks, input_dim, 16)),
        ("stem_k9.bias", (half,)),
        ("stem_ln.weight", (channels,)),
        ("stem_ln.bias", (channels,)),
    ]
    for b in range(num_blocks):
        specs.extend(
            [
                (f"blocks.{b}.dwconv.weight", (kernel_size, channels)),
                (f"blocks.{b}.dwconv.bias", (channels,)),
                (f"blocks.{b}.ln.weight", (channels,)),
                (f"blocks.{b}.ln.bias", (channels,)),
                (f"blocks.{b}.pw1.weight", (exp_blocks, channels, 16)),
                (f"blocks.{b}.pw1.bias", (exp_channels,)),
                (f"blocks.{b}.pw2.weight", (c_blocks, exp_channels, 16)),
                (f"blocks.{b}.pw2.bias", (channels,)),
            ]
        )
        if (global_ctx_block_mask >> b) & 1:
            specs.extend(
                [
                    (f"blocks.{b}.global_ctx.fc1.weight", (bn, 2 * channels)),
                    (f"blocks.{b}.global_ctx.fc1.bias", (bn,)),
                    (f"blocks.{b}.global_ctx.ln.weight", (bn,)),
                    (f"blocks.{b}.global_ctx.ln.bias", (bn,)),
                    (f"blocks.{b}.global_ctx.fc2.weight", (2 * channels, bn)),
                    (f"blocks.{b}.global_ctx.fc2.bias", (2 * channels,)),
                ]
            )
    if bigru_hidden > 0:
        h = bigru_hidden
        specs.extend(
            [
                ("gru.weight_ih_l0", (3 * h, channels)),
                ("gru.weight_hh_l0", (3 * h, h)),
                ("gru.bias_ih_l0", (3 * h,)),
                ("gru.bias_hh_l0", (3 * h,)),
                ("gru.weight_ih_l0_reverse", (3 * h, channels)),
                ("gru.weight_hh_l0_reverse", (3 * h, h)),
                ("gru.bias_ih_l0_reverse", (3 * h,)),
                ("gru.bias_hh_l0_reverse", (3 * h,)),
            ]
        )
    specs.extend(
        [
            ("out_ln.weight", (trunk_dim,)),
            ("out_ln.bias", (trunk_dim,)),
            ("head.weight", (num_states, trunk_dim)),
            ("head.bias", (num_states,)),
            ("crf.start_scores", (num_states,)),
            ("crf.end_scores", (num_states,)),
            ("crf.transitions", (num_states, num_states)),
            ("crf.tax_crf_bias", (LINEAGE_TAX6_CHANNELS, num_states)),
            ("loc_head.attn_proj.weight", (num_loc_classes, trunk_dim)),
            ("loc_head.attn_proj.bias", (num_loc_classes,)),
            (
                "loc_head.loc_fc1.weight",
                (
                    loc_head_bottleneck,
                    (3 * trunk_dim if use_loc_global_ctx else trunk_dim) + LINEAGE_TAX6_CHANNELS,
                ),
            ),
            ("loc_head.loc_fc1.bias", (loc_head_bottleneck,)),
            ("loc_head.loc_ln.weight", (loc_head_bottleneck,)),
            ("loc_head.loc_ln.bias", (loc_head_bottleneck,)),
            ("loc_head.loc_out_weight", (num_loc_classes, loc_head_bottleneck)),
            ("loc_head.loc_out_bias", (num_loc_classes,)),
            ("loc_head.mem_fc1.weight", (loc_head_bottleneck, 2 * trunk_dim + LINEAGE_TAX6_CHANNELS)),
            ("loc_head.mem_fc1.bias", (loc_head_bottleneck,)),
            ("loc_head.mem_ln.weight", (loc_head_bottleneck,)),
            ("loc_head.mem_ln.bias", (loc_head_bottleneck,)),
            ("loc_head.mem_fc2.weight", (num_mem_assoc, loc_head_bottleneck)),
            ("loc_head.mem_fc2.bias", (num_mem_assoc,)),
        ]
    )
    return tuple(specs)


def compute_member_stride_bytes(
    *,
    input_dim: int = FEATURE_DIM_V5,
    channels: int = 128,
    stem_k1: int = 3,
    stem_k2: int = 9,
    kernel_size: int = 7,
    num_blocks: int = 6,
    expand_ratio: int = 2,
    num_states: int = NUM_LATENT_CRF_STATES,
    num_loc_classes: int = PVTOPO_NUM_LOC_CLASSES,
    num_mem_assoc: int = PVTOPO_NUM_MEM_ASSOC,
    global_ctx_block_mask: int = 0x2A,
    global_ctx_bottleneck: int = 16,
    bigru_hidden: int = 0,
    loc_head_bottleneck: int = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    use_loc_global_ctx: bool = False,
) -> int:
    """Computes exact 64B-aligned byte stride for one PVTOPO05 member from header dimensions."""
    total = 0
    for _name, shape in _tensor_specs_for_v5(
        input_dim=input_dim,
        channels=channels,
        stem_k1=stem_k1,
        stem_k2=stem_k2,
        kernel_size=kernel_size,
        num_blocks=num_blocks,
        expand_ratio=expand_ratio,
        num_states=num_states,
        num_loc_classes=num_loc_classes,
        num_mem_assoc=num_mem_assoc,
        global_ctx_block_mask=global_ctx_block_mask,
        global_ctx_bottleneck=global_ctx_bottleneck,
        bigru_hidden=bigru_hidden,
        loc_head_bottleneck=loc_head_bottleneck,
        use_loc_global_ctx=use_loc_global_ctx,
    ):
        numel = 1
        for dim in shape:
            numel *= dim
        total += align64(numel * 4)
    return total


def _validate_grammar_masks(
    legal_start_mask: int,
    legal_end_mask: int,
    next_state_masks: tuple[int, ...],
    num_states: int,
) -> None:
    valid_mask = (1 << num_states) - 1
    if legal_start_mask == 0 or (legal_start_mask & ~valid_mask) != 0:
        raise ValueError(f"PVTOPO05 invalid legal_start_mask: {legal_start_mask:#x}")
    if legal_end_mask == 0 or (legal_end_mask & ~valid_mask) != 0:
        raise ValueError(f"PVTOPO05 invalid legal_end_mask: {legal_end_mask:#x}")
    if len(next_state_masks) != num_states:
        raise ValueError(
            f"PVTOPO05 next_state_masks length {len(next_state_masks)} != {num_states}"
        )
    for idx, mask in enumerate(next_state_masks):
        if mask == 0 or (mask & ~valid_mask) != 0:
            raise ValueError(f"PVTOPO05 invalid next_state_masks[{idx}]: {mask:#x}")


def _validate_temp(name: str, val: float) -> None:
    if not math.isfinite(val) or val < PVTOPO_TEMP_MIN or val > PVTOPO_TEMP_MAX:
        raise ValueError(
            f"PVTOPO05 {name}={val!r} outside [{PVTOPO_TEMP_MIN}, {PVTOPO_TEMP_MAX}]"
        )


@dataclass(frozen=True)
class PvtopoHeader:
    """Typed mirror of the 512-byte PVTOPO05 binary header with strict fail-closed validation."""

    version: int
    arch_id: PvtopoArchId
    payload_offset: int
    payload_bytes: int
    member_stride_bytes: int
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes
    crf_temperatures_f32: tuple[float, float, float, float]
    loc10_temperatures_f32: tuple[tuple[float, ...], ...]
    memassoc4_temperatures_f32: tuple[tuple[float, ...], ...]
    legal_start_mask: int
    legal_end_mask: int
    next_state_masks: tuple[int, ...]
    layer_norm_eps: float
    flags: int
    dilations: tuple[int, ...]
    input_dim: int
    channels: int
    bigru_hidden: int
    num_members: int
    num_states: int
    num_loc_classes: int
    num_mem_assoc: int
    stem_k1: int
    stem_k2: int
    kernel_size: int
    num_blocks: int
    expand_ratio: int
    min_tm_duration_aa: int
    global_ctx_block_mask: int
    global_ctx_bottleneck: int
    loc_head_bottleneck: int = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK
    weight_dtype: int = PVTOPO_WEIGHT_DTYPE_F32

    @property
    def temperatures_f32(self) -> tuple[float, float, float, float]:
        """Alias for crf_temperatures_f32."""
        return self.crf_temperatures_f32

    def __post_init__(self) -> None:
        if self.version != PVTOPO_VERSION_V5:
            raise ValueError(
                f"PVTOPO05 unsupported version {self.version} (expected {PVTOPO_VERSION_V5})"
            )
        if self.arch_id not in (PvtopoArchId.A1_V2_LOC10, PvtopoArchId.A1_V2_BIGRU_LOC10):
            raise ValueError(
                f"PVTOPO05 unsupported arch_id {self.arch_id!r} "
                f"(expected {PvtopoArchId.A1_V2_LOC10!r} or {PvtopoArchId.A1_V2_BIGRU_LOC10!r})"
            )
        if self.arch_id is PvtopoArchId.A1_V2_LOC10 and self.bigru_hidden != 0:
            raise ValueError(
                f"PVTOPO05 A1V2Loc10 requires bigru_hidden == 0, got {self.bigru_hidden}"
            )
        if self.arch_id is PvtopoArchId.A1_V2_BIGRU_LOC10 and (
            self.bigru_hidden < 1 or self.bigru_hidden > PVTOPO_MAX_BIGRU_HIDDEN
        ):
            raise ValueError(
                f"PVTOPO05 A1V2BiGruLoc10 requires 1 <= bigru_hidden <= {PVTOPO_MAX_BIGRU_HIDDEN}, "
                f"got {self.bigru_hidden}"
            )
        if (self.flags & PVTOPO_V5_CANONICAL_FLAGS) != PVTOPO_V5_CANONICAL_FLAGS or (
            self.flags & ~PVTOPO_V5_VALID_FLAGS_MASK
        ) != 0:
            raise ValueError(
                f"PVTOPO05 invalid flags {self.flags:#x} "
                f"(required {PVTOPO_V5_CANONICAL_FLAGS:#x}, valid mask {PVTOPO_V5_VALID_FLAGS_MASK:#x})"
            )
        if self.weight_dtype != PVTOPO_WEIGHT_DTYPE_F32:
            raise ValueError(
                f"PVTOPO05 unsupported weight_dtype {self.weight_dtype} "
                f"(only {PVTOPO_WEIGHT_DTYPE_F32}=f32 supported)"
            )
        if self.input_dim != FEATURE_DIM_V5:
            raise ValueError(f"PVTOPO05 input_dim {self.input_dim} != {FEATURE_DIM_V5}")
        if self.num_states != NUM_LATENT_CRF_STATES:
            raise ValueError(
                f"PVTOPO05 num_states {self.num_states} != {NUM_LATENT_CRF_STATES}"
            )
        if self.num_loc_classes != PVTOPO_NUM_LOC_CLASSES:
            raise ValueError(
                f"PVTOPO05 num_loc_classes {self.num_loc_classes} != {PVTOPO_NUM_LOC_CLASSES}"
            )
        if self.num_mem_assoc != PVTOPO_NUM_MEM_ASSOC:
            raise ValueError(
                f"PVTOPO05 num_mem_assoc {self.num_mem_assoc} != {PVTOPO_NUM_MEM_ASSOC}"
            )
        if self.channels < 32 or self.channels > PVTOPO_MAX_CHANNELS or (self.channels % 32) != 0:
            raise ValueError(
                f"PVTOPO05 channels {self.channels} must be in 32..={PVTOPO_MAX_CHANNELS} "
                "and a multiple of 32"
            )
        if self.stem_k1 < 1 or (self.stem_k1 % 2) == 0:
            raise ValueError(f"PVTOPO05 stem_k1 {self.stem_k1} must be odd >= 1")
        if self.stem_k2 < 1 or (self.stem_k2 % 2) == 0:
            raise ValueError(f"PVTOPO05 stem_k2 {self.stem_k2} must be odd >= 1")
        if self.kernel_size < 1 or (self.kernel_size % 2) == 0:
            raise ValueError(f"PVTOPO05 kernel_size {self.kernel_size} must be odd >= 1")
        if self.num_blocks < 1 or self.num_blocks > PVTOPO_MAX_BLOCKS:
            raise ValueError(
                f"PVTOPO05 num_blocks {self.num_blocks} out of 1..={PVTOPO_MAX_BLOCKS}"
            )
        if self.expand_ratio < 1:
            raise ValueError(f"PVTOPO05 expand_ratio {self.expand_ratio} must be >= 1")
        if (
            self.min_tm_duration_aa < 1
            or self.min_tm_duration_aa > PVTOPO_MAX_MIN_TM_DURATION_AA
        ):
            raise ValueError(
                f"PVTOPO05 min_tm_duration_aa {self.min_tm_duration_aa} "
                f"out of 1..={PVTOPO_MAX_MIN_TM_DURATION_AA}"
            )
        valid_blk_mask = (1 << self.num_blocks) - 1
        if self.global_ctx_block_mask < 0 or (self.global_ctx_block_mask & ~valid_blk_mask) != 0:
            raise ValueError(
                f"PVTOPO05 global_ctx_block_mask {self.global_ctx_block_mask:#x} "
                f"sets bits outside 0..{self.num_blocks - 1}"
            )
        if self.global_ctx_block_mask != 0 and self.global_ctx_bottleneck < 1:
            raise ValueError(
                "PVTOPO05 global_ctx_bottleneck must be >= 1 when global_ctx_block_mask != 0"
            )
        if self.global_ctx_bottleneck < 0 or self.global_ctx_bottleneck > 255:
            raise ValueError(
                f"PVTOPO05 global_ctx_bottleneck {self.global_ctx_bottleneck} out of u8 range"
            )
        if self.loc_head_bottleneck < 1 or self.loc_head_bottleneck > 255:
            raise ValueError(
                f"PVTOPO05 loc_head_bottleneck {self.loc_head_bottleneck} out of 1..=255"
            )
        if len(self.dilations) != PVTOPO_MAX_BLOCKS:
            raise ValueError(f"PVTOPO05 dilations must have length {PVTOPO_MAX_BLOCKS}")
        for idx in range(self.num_blocks):
            if self.dilations[idx] < 1:
                raise ValueError(
                    f"PVTOPO05 active dilation[{idx}] must be >= 1, got {self.dilations[idx]}"
                )
        for idx in range(self.num_blocks, PVTOPO_MAX_BLOCKS):
            if self.dilations[idx] != 0:
                raise ValueError(
                    f"PVTOPO05 inactive dilation[{idx}] must be 0, got {self.dilations[idx]}"
                )
        if not math.isfinite(self.layer_norm_eps) or self.layer_norm_eps <= 0.0:
            raise ValueError(
                f"PVTOPO05 layer_norm_eps must be finite > 0, got {self.layer_norm_eps!r}"
            )
        if self.num_members < 1 or self.num_members > PVTOPO_MAX_MEMBERS:
            raise ValueError(
                f"PVTOPO05 num_members {self.num_members} out of 1..={PVTOPO_MAX_MEMBERS}"
            )
        if len(self.crf_temperatures_f32) != 4:
            raise ValueError("PVTOPO05 crf_temperatures_f32 must contain exactly 4 regime values")
        for r_i, t_val in enumerate(self.crf_temperatures_f32):
            _validate_temp(f"crf_temperatures_f32[{r_i}]", t_val)
        if len(self.loc10_temperatures_f32) != 4:
            raise ValueError("PVTOPO05 loc10_temperatures_f32 must have 4 regimes")
        for r_i, row in enumerate(self.loc10_temperatures_f32):
            if len(row) != PVTOPO_NUM_LOC_CLASSES:
                raise ValueError(
                    f"PVTOPO05 loc10_temperatures_f32[{r_i}] length != {PVTOPO_NUM_LOC_CLASSES}"
                )
            for c_i, t_val in enumerate(row):
                _validate_temp(f"loc10_temperatures_f32[{r_i}][{c_i}]", t_val)
        if len(self.memassoc4_temperatures_f32) != 4:
            raise ValueError("PVTOPO05 memassoc4_temperatures_f32 must have 4 regimes")
        for r_i, row in enumerate(self.memassoc4_temperatures_f32):
            if len(row) != PVTOPO_NUM_MEM_ASSOC:
                raise ValueError(
                    f"PVTOPO05 memassoc4_temperatures_f32[{r_i}] length != {PVTOPO_NUM_MEM_ASSOC}"
                )
            for m_i, t_val in enumerate(row):
                _validate_temp(f"memassoc4_temperatures_f32[{r_i}][{m_i}]", t_val)
        if len(self.payload_sha256) != 32:
            raise ValueError(
                f"PVTOPO05 payload_sha256 must be 32 bytes, got {len(self.payload_sha256)}"
            )
        _validate_grammar_masks(
            self.legal_start_mask,
            self.legal_end_mask,
            self.next_state_masks,
            self.num_states,
        )
        if self.payload_offset != PVTOPO_HEADER_BYTES or (self.payload_offset % PVTOPO_ALIGN) != 0:
            raise ValueError(
                f"PVTOPO05 payload_offset {self.payload_offset} != {PVTOPO_HEADER_BYTES}"
            )
        expected_stride = self.expected_member_stride()
        if self.member_stride_bytes != expected_stride or (self.member_stride_bytes % PVTOPO_ALIGN) != 0:
            raise ValueError(
                f"PVTOPO05 member_stride_bytes {self.member_stride_bytes} != expected {expected_stride}"
            )
        expected_payload = self.num_members * self.member_stride_bytes
        if self.payload_bytes != expected_payload or (self.payload_bytes % PVTOPO_ALIGN) != 0:
            raise ValueError(
                f"PVTOPO05 payload_bytes {self.payload_bytes} != expected {expected_payload}"
            )

    @property
    def active_dilations(self) -> tuple[int, ...]:
        return self.dilations[: self.num_blocks]

    @property
    def use_loc_global_ctx(self) -> bool:
        return (self.flags & PVTOPO_FLAG_LOC10_GLOBAL_CTX) != 0

    def expected_member_stride(self) -> int:
        return compute_member_stride_bytes(
            input_dim=self.input_dim,
            channels=self.channels,
            stem_k1=self.stem_k1,
            stem_k2=self.stem_k2,
            kernel_size=self.kernel_size,
            num_blocks=self.num_blocks,
            expand_ratio=self.expand_ratio,
            num_states=self.num_states,
            num_loc_classes=self.num_loc_classes,
            num_mem_assoc=self.num_mem_assoc,
            global_ctx_block_mask=self.global_ctx_block_mask,
            global_ctx_bottleneck=self.global_ctx_bottleneck,
            bigru_hidden=self.bigru_hidden,
            loc_head_bottleneck=self.loc_head_bottleneck,
            use_loc_global_ctx=self.use_loc_global_ctx,
        )

    def pack(self) -> bytes:
        """Serializes the 512-byte PVTOPO05 header and populates exact Castagnoli header_crc32c."""
        loc10_flat = [t for row in self.loc10_temperatures_f32 for t in row]
        mem4_flat = [t for row in self.memassoc4_temperatures_f32 for t in row]
        raw_zero_crc = PVTOPO05_HEADER_STRUCT.pack(
            PVTOPO_MAGIC,
            self.version,
            int(self.arch_id),
            self.payload_offset,
            self.payload_bytes,
            self.member_stride_bytes,
            self.payload_crc32c,
            0,
            self.payload_sha256,
            *self.crf_temperatures_f32,
            *loc10_flat,
            *mem4_flat,
            self.legal_start_mask,
            self.legal_end_mask,
            *self.next_state_masks,
            self.layer_norm_eps,
            self.flags,
            *self.dilations,
            self.input_dim,
            self.channels,
            self.bigru_hidden,
            self.num_members,
            self.num_states,
            self.num_loc_classes,
            self.num_mem_assoc,
            self.stem_k1,
            self.stem_k2,
            self.kernel_size,
            self.num_blocks,
            self.expand_ratio,
            self.min_tm_duration_aa,
            self.global_ctx_block_mask,
            self.global_ctx_bottleneck,
            self.loc_head_bottleneck,
            self.weight_dtype,
            _ZERO_RESERVED_48,
        )
        hdr_crc = crc32c(
            raw_zero_crc[PVTOPO_HEADER_CRC_END:PVTOPO_HEADER_BYTES],
            init=crc32c(raw_zero_crc[0:PVTOPO_HEADER_CRC_OFFSET]),
        )
        return (
            raw_zero_crc[0:PVTOPO_HEADER_CRC_OFFSET]
            + struct.pack("<I", hdr_crc)
            + raw_zero_crc[PVTOPO_HEADER_CRC_END:PVTOPO_HEADER_BYTES]
        )

    @classmethod
    def from_bytes(cls, buf: bytes | bytearray | memoryview) -> PvtopoHeader:
        """Fail-closed deserialization and validation of a 512-byte PVTOPO05 header."""
        if len(buf) < PVTOPO_HEADER_BYTES:
            raise ValueError(
                f"PVTOPO05 buffer too short: {len(buf)} B (< {PVTOPO_HEADER_BYTES} B)"
            )
        fields = PVTOPO05_HEADER_STRUCT.unpack_from(buf, 0)
        magic = bytes(fields[0])
        if magic != PVTOPO_MAGIC:
            raise ValueError(
                f"PVTOPO05 invalid magic {magic!r} (expected {PVTOPO_MAGIC!r}; "
                "legacy PVTOPO01..PVTOPO04 files are rejected fail-closed)"
            )
        version = int(fields[1])
        arch_raw = int(fields[2])
        try:
            arch_id = PvtopoArchId(arch_raw)
        except ValueError as err:
            raise ValueError(f"PVTOPO05 unsupported arch_id {arch_raw}") from err

        payload_offset = int(fields[3])
        payload_bytes = int(fields[4])
        member_stride_bytes = int(fields[5])
        payload_crc = int(fields[6])
        stored_hdr_crc = int(fields[7])
        payload_sha256 = bytes(fields[8])

        crf_temps = (float(fields[9]), float(fields[10]), float(fields[11]), float(fields[12]))
        loc10_flat = [float(v) for v in fields[13:53]]
        loc10_temps = tuple(
            tuple(loc10_flat[r * PVTOPO_NUM_LOC_CLASSES : (r + 1) * PVTOPO_NUM_LOC_CLASSES])
            for r in range(4)
        )
        mem4_flat = [float(v) for v in fields[53:69]]
        mem4_temps = tuple(
            tuple(mem4_flat[r * PVTOPO_NUM_MEM_ASSOC : (r + 1) * PVTOPO_NUM_MEM_ASSOC])
            for r in range(4)
        )

        legal_start_mask = int(fields[69])
        legal_end_mask = int(fields[70])
        next_state_masks = tuple(int(v) for v in fields[71:94])
        layer_norm_eps = float(fields[94])
        flags = int(fields[95])
        dilations = tuple(int(v) for v in fields[96:104])
        input_dim = int(fields[104])
        channels = int(fields[105])
        bigru_hidden = int(fields[106])
        num_members = int(fields[107])
        num_states = int(fields[108])
        num_loc_classes = int(fields[109])
        num_mem_assoc = int(fields[110])
        stem_k1 = int(fields[111])
        stem_k2 = int(fields[112])
        kernel_size = int(fields[113])
        num_blocks = int(fields[114])
        expand_ratio = int(fields[115])
        min_tm_duration_aa = int(fields[116])
        global_ctx_block_mask = int(fields[117])
        global_ctx_bottleneck = int(fields[118])
        loc_head_bottleneck = int(fields[119])
        weight_dtype = int(fields[120])
        reserved = bytes(fields[121])

        actual_hdr_crc = crc32c(
            buf[PVTOPO_HEADER_CRC_END:PVTOPO_HEADER_BYTES],
            init=crc32c(buf[0:PVTOPO_HEADER_CRC_OFFSET]),
        )
        if actual_hdr_crc != stored_hdr_crc:
            raise ValueError(
                f"PVTOPO05 header CRC32C mismatch "
                f"(stored {stored_hdr_crc:#010x}, actual {actual_hdr_crc:#010x})"
            )
        if reserved != _ZERO_RESERVED_48:
            raise ValueError("PVTOPO05 header reserved[48] bytes must all be zero")

        return cls(
            version=version,
            arch_id=arch_id,
            payload_offset=payload_offset,
            payload_bytes=payload_bytes,
            member_stride_bytes=member_stride_bytes,
            payload_crc32c=payload_crc,
            header_crc32c=stored_hdr_crc,
            payload_sha256=payload_sha256,
            crf_temperatures_f32=crf_temps,
            loc10_temperatures_f32=loc10_temps,
            memassoc4_temperatures_f32=mem4_temps,
            legal_start_mask=legal_start_mask,
            legal_end_mask=legal_end_mask,
            next_state_masks=next_state_masks,
            layer_norm_eps=layer_norm_eps,
            flags=flags,
            dilations=dilations,
            input_dim=input_dim,
            channels=channels,
            bigru_hidden=bigru_hidden,
            num_members=num_members,
            num_states=num_states,
            num_loc_classes=num_loc_classes,
            num_mem_assoc=num_mem_assoc,
            stem_k1=stem_k1,
            stem_k2=stem_k2,
            kernel_size=kernel_size,
            num_blocks=num_blocks,
            expand_ratio=expand_ratio,
            min_tm_duration_aa=min_tm_duration_aa,
            global_ctx_block_mask=global_ctx_block_mask,
            global_ctx_bottleneck=global_ctx_bottleneck,
            loc_head_bottleneck=loc_head_bottleneck,
            weight_dtype=weight_dtype,
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "magic": PVTOPO_MAGIC.decode("ascii"),
            "version": self.version,
            "arch_id": int(self.arch_id),
            "arch_name": self.arch_id.name,
            "num_members": self.num_members,
            "num_states": self.num_states,
            "num_loc_classes": self.num_loc_classes,
            "num_mem_assoc": self.num_mem_assoc,
            "input_dim": self.input_dim,
            "channels": self.channels,
            "bigru_hidden": self.bigru_hidden,
            "stem_k1": self.stem_k1,
            "stem_k2": self.stem_k2,
            "kernel_size": self.kernel_size,
            "num_blocks": self.num_blocks,
            "expand_ratio": self.expand_ratio,
            "min_tm_duration_aa": self.min_tm_duration_aa,
            "global_ctx_block_mask": self.global_ctx_block_mask,
            "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "loc_head_bottleneck": self.loc_head_bottleneck,
            "weight_dtype": self.weight_dtype,
            "dilations": list(self.dilations),
            "layer_norm_eps": self.layer_norm_eps,
            "flags": self.flags,
            "crf_temperatures_f32": list(self.crf_temperatures_f32),
            "loc10_temperatures_f32": [list(r) for r in self.loc10_temperatures_f32],
            "memassoc4_temperatures_f32": [list(r) for r in self.memassoc4_temperatures_f32],
            "legal_start_mask": self.legal_start_mask,
            "legal_end_mask": self.legal_end_mask,
            "next_state_masks": list(self.next_state_masks),
            "payload_offset": self.payload_offset,
            "member_stride_bytes": self.member_stride_bytes,
            "payload_bytes": self.payload_bytes,
            "payload_crc32c": self.payload_crc32c,
            "header_crc32c": self.header_crc32c,
            "payload_sha256_hex": self.payload_sha256.hex(),
        }


@dataclass(frozen=True)
class PvtopoGlobalCtxView:
    """Zero-copy read-only views for one MaskedGlobalContextGate FiLM block."""

    fc1_weight: npt.NDArray[np.float32]  # [bn, 2*C]
    fc1_bias: npt.NDArray[np.float32]  # [bn]
    ln_weight: npt.NDArray[np.float32]  # [bn]
    ln_bias: npt.NDArray[np.float32]  # [bn]
    fc2_weight: npt.NDArray[np.float32]  # [2*C, bn]
    fc2_bias: npt.NDArray[np.float32]  # [2*C]


@dataclass(frozen=True)
class PvtopoBlockView:
    """Zero-copy read-only views for one dilated depthwise-separable block."""

    dwconv_weight: npt.NDArray[np.float32]  # [K, C]
    dwconv_bias: npt.NDArray[np.float32]  # [C]
    ln_weight: npt.NDArray[np.float32]  # [C]
    ln_bias: npt.NDArray[np.float32]  # [C]
    pw1_weight: npt.NDArray[np.float32]  # [C*expand//16, C, 16]
    pw1_bias: npt.NDArray[np.float32]  # [C*expand]
    pw2_weight: npt.NDArray[np.float32]  # [C//16, C*expand, 16]
    pw2_bias: npt.NDArray[np.float32]  # [C]
    global_ctx: PvtopoGlobalCtxView | None = None


@dataclass(frozen=True)
class PvtopoBiGruView:
    """Zero-copy read-only views for an optional 1-layer bidirectional GRU."""

    weight_ih_l0: npt.NDArray[np.float32]  # [3H, C]
    weight_hh_l0: npt.NDArray[np.float32]  # [3H, H]
    bias_ih_l0: npt.NDArray[np.float32]  # [3H]
    bias_hh_l0: npt.NDArray[np.float32]  # [3H]
    weight_ih_l0_reverse: npt.NDArray[np.float32]  # [3H, C]
    weight_hh_l0_reverse: npt.NDArray[np.float32]  # [3H, H]
    bias_ih_l0_reverse: npt.NDArray[np.float32]  # [3H]
    bias_hh_l0_reverse: npt.NDArray[np.float32]  # [3H]


@dataclass(frozen=True)
class PvtopoLocHeadView:
    """Zero-copy read-only views for the decoupled LOC10 + MemAssoc4 head."""

    attn_proj_weight: npt.NDArray[np.float32]  # [10, D]
    attn_proj_bias: npt.NDArray[np.float32]  # [10]
    loc_fc1_weight: npt.NDArray[np.float32]  # [bn, D + 6]
    loc_fc1_bias: npt.NDArray[np.float32]  # [bn]
    loc_ln_weight: npt.NDArray[np.float32]  # [bn]
    loc_ln_bias: npt.NDArray[np.float32]  # [bn]
    loc_out_weight: npt.NDArray[np.float32]  # [10, bn]
    loc_out_bias: npt.NDArray[np.float32]  # [10]
    mem_fc1_weight: npt.NDArray[np.float32]  # [bn, 2*D + 6]
    mem_fc1_bias: npt.NDArray[np.float32]  # [bn]
    mem_ln_weight: npt.NDArray[np.float32]  # [bn]
    mem_ln_bias: npt.NDArray[np.float32]  # [bn]
    mem_fc2_weight: npt.NDArray[np.float32]  # [4, bn]
    mem_fc2_bias: npt.NDArray[np.float32]  # [4]


@dataclass(frozen=True)
class PvtopoMemberView:
    """Zero-copy read-only views for one complete PVTOPO05 member inside a mmap."""

    stem_k3_weight: npt.NDArray[np.float32]  # [stem_k1, C//32, in_dim, 16]
    stem_k3_bias: npt.NDArray[np.float32]  # [C//2]
    stem_k9_weight: npt.NDArray[np.float32]  # [stem_k2, C//32, in_dim, 16]
    stem_k9_bias: npt.NDArray[np.float32]  # [C//2]
    stem_ln_weight: npt.NDArray[np.float32]  # [C]
    stem_ln_bias: npt.NDArray[np.float32]  # [C]
    blocks: tuple[PvtopoBlockView, ...]
    gru: PvtopoBiGruView | None
    out_ln_weight: npt.NDArray[np.float32]  # [D]
    out_ln_bias: npt.NDArray[np.float32]  # [D]
    head_weight: npt.NDArray[np.float32]  # [23, D]
    head_bias: npt.NDArray[np.float32]  # [23]
    crf_start_scores: npt.NDArray[np.float32]  # [23]
    crf_end_scores: npt.NDArray[np.float32]  # [23]
    crf_transitions: npt.NDArray[np.float32]  # [23, 23]
    crf_tax_bias: npt.NDArray[np.float32]  # [6, 23]
    loc_head: PvtopoLocHeadView
    tensor_offsets: dict[str, int]


class MmapPvtopoModel:
    """Zero-copy read-only mmap view over a validated PVTOPO05 binary weight file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mmap: mmap.mmap | None = None
        self.header: PvtopoHeader
        self.members: tuple[PvtopoMemberView, ...] = ()
        try:
            file_size = os.fstat(self._file.fileno()).st_size
            if file_size < PVTOPO_HEADER_BYTES:
                raise ValueError(
                    f"{self.path.name}: file too short ({file_size} B < {PVTOPO_HEADER_BYTES} B)"
                )
            mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmap = mm
            view = memoryview(mm)
            try:
                header = PvtopoHeader.from_bytes(view[:PVTOPO_HEADER_BYTES])
                expected_size = header.payload_offset + header.payload_bytes
                if file_size != expected_size:
                    raise ValueError(
                        f"{self.path.name}: file size {file_size} B != expected {expected_size} B"
                    )
                payload_view = view[header.payload_offset : expected_size]
                actual_crc = crc32c(payload_view)
                if actual_crc != header.payload_crc32c:
                    raise ValueError(
                        f"{self.path.name}: payload CRC32C mismatch "
                        f"(stored {header.payload_crc32c:#010x}, actual {actual_crc:#010x})"
                    )
                actual_sha = hashlib.sha256(payload_view).digest()
                if actual_sha != header.payload_sha256:
                    raise ValueError(
                        f"{self.path.name}: payload SHA-256 mismatch "
                        f"(stored {header.payload_sha256.hex()}, actual {actual_sha.hex()})"
                    )
                specs = _tensor_specs_for_v5(
                    input_dim=header.input_dim,
                    channels=header.channels,
                    stem_k1=header.stem_k1,
                    stem_k2=header.stem_k2,
                    kernel_size=header.kernel_size,
                    num_blocks=header.num_blocks,
                    expand_ratio=header.expand_ratio,
                    num_states=header.num_states,
                    num_loc_classes=header.num_loc_classes,
                    num_mem_assoc=header.num_mem_assoc,
                    global_ctx_block_mask=header.global_ctx_block_mask,
                    global_ctx_bottleneck=header.global_ctx_bottleneck,
                    bigru_hidden=header.bigru_hidden,
                    loc_head_bottleneck=header.loc_head_bottleneck,
                    use_loc_global_ctx=header.use_loc_global_ctx,
                )
                members_list: list[PvtopoMemberView] = []
                for m_idx in range(header.num_members):
                    member_base = header.payload_offset + m_idx * header.member_stride_bytes
                    if (member_base % PVTOPO_ALIGN) != 0:
                        raise ValueError(
                            f"{self.path.name}: member {m_idx} offset {member_base} not 64B aligned"
                        )
                    cursor = member_base
                    tensors: dict[str, npt.NDArray[np.float32]] = {}
                    offsets: dict[str, int] = {}
                    for name, shape in specs:
                        if (cursor % PVTOPO_ALIGN) != 0:
                            raise ValueError(
                                f"{self.path.name}: member {m_idx} tensor '{name}' offset {cursor} not 64B aligned"
                            )
                        numel = 1
                        for dim in shape:
                            numel *= dim
                        raw_bytes = numel * 4
                        padded_bytes = align64(raw_bytes)
                        arr: npt.NDArray[np.float32] = np.frombuffer(
                            mm, dtype="<f4", count=numel, offset=cursor
                        ).reshape(shape)
                        arr.flags.writeable = False
                        if not bool(np.all(np.isfinite(arr))):
                            raise ValueError(
                                f"{self.path.name}: member {m_idx} tensor '{name}' contains non-finite float32"
                            )
                        pad_bytes = padded_bytes - raw_bytes
                        if pad_bytes > 0:
                            pad_slice = view[cursor + raw_bytes : cursor + padded_bytes]
                            if any(pad_slice):
                                raise ValueError(
                                    f"{self.path.name}: member {m_idx} tensor '{name}' has non-zero tail padding"
                                )
                        tensors[name] = arr
                        offsets[name] = cursor
                        cursor += padded_bytes
                    if cursor - member_base != header.member_stride_bytes:
                        raise ValueError(
                            f"{self.path.name}: member {m_idx} consumed {cursor - member_base} B "
                            f"!= stride {header.member_stride_bytes} B"
                        )
                    blocks_list: list[PvtopoBlockView] = []
                    for b in range(header.num_blocks):
                        gctx: PvtopoGlobalCtxView | None = None
                        if (header.global_ctx_block_mask >> b) & 1:
                            gctx = PvtopoGlobalCtxView(
                                fc1_weight=tensors[f"blocks.{b}.global_ctx.fc1.weight"],
                                fc1_bias=tensors[f"blocks.{b}.global_ctx.fc1.bias"],
                                ln_weight=tensors[f"blocks.{b}.global_ctx.ln.weight"],
                                ln_bias=tensors[f"blocks.{b}.global_ctx.ln.bias"],
                                fc2_weight=tensors[f"blocks.{b}.global_ctx.fc2.weight"],
                                fc2_bias=tensors[f"blocks.{b}.global_ctx.fc2.bias"],
                            )
                        blocks_list.append(
                            PvtopoBlockView(
                                dwconv_weight=tensors[f"blocks.{b}.dwconv.weight"],
                                dwconv_bias=tensors[f"blocks.{b}.dwconv.bias"],
                                ln_weight=tensors[f"blocks.{b}.ln.weight"],
                                ln_bias=tensors[f"blocks.{b}.ln.bias"],
                                pw1_weight=tensors[f"blocks.{b}.pw1.weight"],
                                pw1_bias=tensors[f"blocks.{b}.pw1.bias"],
                                pw2_weight=tensors[f"blocks.{b}.pw2.weight"],
                                pw2_bias=tensors[f"blocks.{b}.pw2.bias"],
                                global_ctx=gctx,
                            )
                        )
                    gru_view: PvtopoBiGruView | None = (
                        PvtopoBiGruView(
                            weight_ih_l0=tensors["gru.weight_ih_l0"],
                            weight_hh_l0=tensors["gru.weight_hh_l0"],
                            bias_ih_l0=tensors["gru.bias_ih_l0"],
                            bias_hh_l0=tensors["gru.bias_hh_l0"],
                            weight_ih_l0_reverse=tensors["gru.weight_ih_l0_reverse"],
                            weight_hh_l0_reverse=tensors["gru.weight_hh_l0_reverse"],
                            bias_ih_l0_reverse=tensors["gru.bias_ih_l0_reverse"],
                            bias_hh_l0_reverse=tensors["gru.bias_hh_l0_reverse"],
                        )
                        if header.bigru_hidden > 0
                        else None
                    )
                    loc_view = PvtopoLocHeadView(
                        attn_proj_weight=tensors["loc_head.attn_proj.weight"],
                        attn_proj_bias=tensors["loc_head.attn_proj.bias"],
                        loc_fc1_weight=tensors["loc_head.loc_fc1.weight"],
                        loc_fc1_bias=tensors["loc_head.loc_fc1.bias"],
                        loc_ln_weight=tensors["loc_head.loc_ln.weight"],
                        loc_ln_bias=tensors["loc_head.loc_ln.bias"],
                        loc_out_weight=tensors["loc_head.loc_out_weight"],
                        loc_out_bias=tensors["loc_head.loc_out_bias"],
                        mem_fc1_weight=tensors["loc_head.mem_fc1.weight"],
                        mem_fc1_bias=tensors["loc_head.mem_fc1.bias"],
                        mem_ln_weight=tensors["loc_head.mem_ln.weight"],
                        mem_ln_bias=tensors["loc_head.mem_ln.bias"],
                        mem_fc2_weight=tensors["loc_head.mem_fc2.weight"],
                        mem_fc2_bias=tensors["loc_head.mem_fc2.bias"],
                    )
                    members_list.append(
                        PvtopoMemberView(
                            stem_k3_weight=tensors["stem_k3.weight"],
                            stem_k3_bias=tensors["stem_k3.bias"],
                            stem_k9_weight=tensors["stem_k9.weight"],
                            stem_k9_bias=tensors["stem_k9.bias"],
                            stem_ln_weight=tensors["stem_ln.weight"],
                            stem_ln_bias=tensors["stem_ln.bias"],
                            blocks=tuple(blocks_list),
                            gru=gru_view,
                            out_ln_weight=tensors["out_ln.weight"],
                            out_ln_bias=tensors["out_ln.bias"],
                            head_weight=tensors["head.weight"],
                            head_bias=tensors["head.bias"],
                            crf_start_scores=tensors["crf.start_scores"],
                            crf_end_scores=tensors["crf.end_scores"],
                            crf_transitions=tensors["crf.transitions"],
                            crf_tax_bias=tensors["crf.tax_crf_bias"],
                            loc_head=loc_view,
                            tensor_offsets=offsets,
                        )
                    )
                self.header = header
                self.members = tuple(members_list)
            finally:
                view.release()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.members = ()
        if not self._file.closed:
            self._file.close()
        if self._mmap is not None and not self._mmap.closed:
            with contextlib.suppress(BufferError):
                self._mmap.close()
        self._mmap = None

    def __enter__(self) -> MmapPvtopoModel:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# BLIS & Tap-First Weight Packing
# ---------------------------------------------------------------------------


def pack_linear_blis(weight: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """Packs row-major [N, K] (N % 16 == 0) into BLIS [N // 16, K, 16] panels."""
    w = np.ascontiguousarray(weight, dtype="<f4")
    if w.ndim != 2:
        raise ValueError(f"pack_linear_blis expects 2D array, got {w.shape}")
    n_out, k_in = w.shape
    if n_out < 16 or (n_out % 16) != 0:
        raise ValueError(f"pack_linear_blis requires N >= 16 and N % 16 == 0, got N={n_out}")
    return np.ascontiguousarray(
        w.reshape(n_out // 16, 16, k_in).transpose(0, 2, 1),
        dtype="<f4",
    )


def pack_stem_conv_blis(weight: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """Packs Conv1d [C_out, C_in, K_stem] (C_out % 16 == 0) into [K_stem, C_out // 16, C_in, 16]."""
    w = np.ascontiguousarray(weight, dtype="<f4")
    if w.ndim != 3:
        raise ValueError(f"pack_stem_conv_blis expects 3D array, got {w.shape}")
    c_out, c_in, k_stem = w.shape
    if c_out < 16 or (c_out % 16) != 0:
        raise ValueError(f"pack_stem_conv_blis requires C_out % 16 == 0, got {c_out}")
    return np.ascontiguousarray(
        w.transpose(2, 0, 1).reshape(k_stem, c_out // 16, 16, c_in).transpose(0, 1, 3, 2),
        dtype="<f4",
    )


def pack_dwconv_tap_first(weight: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """Packs depthwise Conv1d [C, 1, K] into tap-first [K, C] for contiguous SIMD FMA."""
    w = np.ascontiguousarray(weight, dtype="<f4")
    if w.ndim != 3 or w.shape[1] != 1:
        raise ValueError(f"pack_dwconv_tap_first expects [C, 1, K], got {w.shape}")
    return np.ascontiguousarray(w[:, 0, :].T, dtype="<f4")


# ---------------------------------------------------------------------------
# Pure-NumPy Zero-PyTorch 87-ch Feature Builder, Trunk, BiGRU, 18-State CRF & LOC10 Head
# ---------------------------------------------------------------------------


def build_features_numpy(
    aa_u8: npt.NDArray[Any],
    msa_profile_f32: npt.NDArray[Any],
    has_msa_col: npt.NDArray[Any],
    struct_3d_f32: npt.NDArray[Any],
    has_3d_col: npt.NDArray[Any],
    lineage_tax6: int,
    *,
    n_eff: float = 1.0,
    regime: ModalityRegime = ModalityRegime.SEQ_1D_MSA_3D,
    adversarial_mask_nterm_3d_aa: int = 0,
) -> npt.NDArray[np.float32]:
    """Pure-NumPy [L, 87] float32 feature builder matching dataset.build_protein_sample_with_targets.

    Layout (87 channels, PVTOPO05):
      [0..21)  21 AA one-hot (0..19 canonical + 20 Unknown)
      [21..43) 22 MSA profile (20 AA freqs + Ekeberg gap_frac + norm_entropy)
      [43]      1 continuous MSA confidence has_msa_col * clamp(log2(1 + max(n_eff, 0)) / 6, 0, 1)
      [44..47)  3 partial-missingness-safe PSSM profile channels (Hessa dG, beta-moment, dH_msa cliff)
      [47..53)  6 non-slab 3D features (dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col)
      [53..59)  6 LineageTax6 one-hot (Unknown, EukNonPlastid, EukPlastid, BacGramNeg, BacGramPos, Arc)
      [59..64)  5 length-invariant N/C-term positional encodings
      [64..87) 23 deterministic pure-Rust-portable 1D biophysical channels (18 v4 + 5 v5 motifs)
    """
    aa = np.asarray(aa_u8, dtype=np.int64)
    if aa.ndim != 1:
        raise ValueError(f"aa_u8 must be 1D, got shape {aa.shape}")
    seq_len = int(aa.shape[0])
    if seq_len <= 0:
        raise ValueError("Cannot build features for 0-length sequence")
    if bool(np.any(aa < 0)) or bool(np.any(aa > UNKNOWN_AA_U8)):
        raise ValueError(f"aa_u8 values must be in 0..={UNKNOWN_AA_U8}")
    if lineage_tax6 < 0 or lineage_tax6 >= LINEAGE_TAX6_CHANNELS:
        raise ValueError(
            f"lineage_tax6 must be in 0..{LINEAGE_TAX6_CHANNELS - 1}, got {lineage_tax6}"
        )

    msa = np.asarray(msa_profile_f32, dtype=np.float32)
    h_msa = np.asarray(has_msa_col, dtype=np.float32)
    s3d = np.asarray(struct_3d_f32, dtype=np.float32)
    h_3d = np.asarray(has_3d_col, dtype=np.float32)
    if msa.shape != (seq_len, MSA_PROFILE_CHANNELS) or h_msa.shape != (seq_len,):
        raise ValueError(
            f"MSA feature shape mismatch: msa={msa.shape}, has_msa={h_msa.shape} for L={seq_len}"
        )
    if s3d.shape != (seq_len, STRUCT_3D_CHANNELS_V4) or h_3d.shape != (seq_len,):
        raise ValueError(
            f"3D feature shape mismatch: s3d={s3d.shape}, has_3d={h_3d.shape} for L={seq_len}"
        )

    feats = np.zeros((seq_len, FEATURE_DIM_V5), dtype=np.float32)
    feats[np.arange(seq_len), aa] = np.float32(1.0)

    if regime.use_msa:
        mask_m = (h_msa > 0.5).astype(np.float32)
        feats[:, SLICE_MSA] = msa * mask_m[:, None]
        feats[:, IDX_HAS_MSA] = mask_m * np.float32(neff_to_confidence(n_eff))
        feats[:, SLICE_PSSM_V5] = compute_pssm_profile_features(
            feats[:, SLICE_MSA], feats[:, IDX_HAS_MSA] > 0.0
        )

    if regime.use_3d:
        mask_3d = (h_3d > 0.5).astype(np.float32)
        feats[:, SLICE_3D_V5] = s3d * mask_3d[:, None]
        feats[:, SLICE_3D_V5.start + 5] = mask_3d
        if adversarial_mask_nterm_3d_aa > 0:
            k = min(adversarial_mask_nterm_3d_aa, seq_len)
            feats[:k, SLICE_3D_V5] = np.float32(0.0)

    feats[:, SLICE_TAX6_V5.start + int(lineage_tax6)] = np.float32(1.0)

    pos = np.arange(seq_len, dtype=np.float32)
    feats[:, SLICE_POS_V5.start + 0] = np.minimum(pos / np.float32(80.0), np.float32(1.0))
    feats[:, SLICE_POS_V5.start + 1] = np.exp(-pos / np.float32(20.0))
    feats[:, SLICE_POS_V5.start + 2] = np.exp(-pos / np.float32(60.0))
    feats[0, SLICE_POS_V5.start + 3] = np.float32(1.0)
    feats[:, SLICE_POS_V5.start + 4] = np.exp(-(np.float32(seq_len - 1) - pos) / np.float32(20.0))

    feats[:, SLICE_BIOPHYS_V5] = compute_biophys_1d_features(aa, include_v5_motifs=True)

    if not bool(np.all(np.isfinite(feats))):
        raise ValueError("Constructed 87-ch input features contain non-finite values")
    return feats


build_features_from_raw_numpy = build_features_numpy


def _numpy_gelu_exact(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Exact Gaussian erf-GELU matching PyTorch F.gelu(..., approximate='none') in fp32."""
    erf_vals = np.asarray(
        _VEC_ERF((x * np.float32(_INV_SQRT2)).astype(np.float64)), dtype=np.float32
    )
    return np.asarray(np.float32(0.5) * x * (np.float32(1.0) + erf_vals), dtype=np.float32)


def _numpy_sigmoid_f32(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Overflow-safe sigmoid matching torch.sigmoid in fp32."""
    x64 = np.clip(x.astype(np.float64), -80.0, 80.0)
    return np.asarray(1.0 / (1.0 + np.exp(-x64)), dtype=np.float32)


def _numpy_layer_norm(
    x: npt.NDArray[np.float32],
    weight: npt.NDArray[np.float32],
    bias: npt.NDArray[np.float32],
    eps: float,
) -> npt.NDArray[np.float32]:
    """Exact fp32 LayerNorm over last axis (population variance ddof=0)."""
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True, dtype=np.float32)
    inv_std = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return np.asarray((diff * inv_std) * weight + bias, dtype=np.float32)


def _numpy_matmul_blis(
    x: npt.NDArray[np.float32],
    w_packed: npt.NDArray[np.float32],
    bias: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    out = np.tensordot(x, w_packed, axes=([1], [1])).reshape(x.shape[0], -1)
    return np.asarray(out + bias, dtype=np.float32)


def _numpy_stem_conv_blis(
    features: npt.NDArray[np.float32],
    w_packed: npt.NDArray[np.float32],
    bias: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    seq_len = int(features.shape[0])
    stem_k = int(w_packed.shape[0])
    c_out = int(bias.shape[0])
    stem_pad = (stem_k - 1) // 2
    out = np.broadcast_to(bias, (seq_len, c_out)).copy()
    for tap in range(stem_k):
        shift = tap - stem_pad
        if shift >= 0:
            n_valid = seq_len - shift
            if n_valid > 0:
                out[:n_valid] += np.tensordot(
                    features[shift:], w_packed[tap], axes=([1], [1])
                ).reshape(n_valid, c_out)
        else:
            offset = -shift
            n_valid = seq_len - offset
            if n_valid > 0:
                out[offset:] += np.tensordot(
                    features[:n_valid], w_packed[tap], axes=([1], [1])
                ).reshape(n_valid, c_out)
    return out


def _numpy_global_ctx_film(
    h: npt.NDArray[np.float32],
    gctx: PvtopoGlobalCtxView,
    eps: float,
) -> npt.NDArray[np.float32]:
    channels = int(h.shape[1])
    g_mean = h.mean(axis=0, dtype=np.float32)
    g_max = h.max(axis=0).astype(np.float32, copy=False)
    ctx = np.concatenate([g_mean, g_max], axis=0)
    u = np.asarray(ctx @ gctx.fc1_weight.T + gctx.fc1_bias, dtype=np.float32)
    u = _numpy_layer_norm(u[None, :], gctx.ln_weight, gctx.ln_bias, eps)[0]
    u = _numpy_gelu_exact(u)
    gb = np.asarray(u @ gctx.fc2_weight.T + gctx.fc2_bias, dtype=np.float32)
    gamma_raw = gb[:channels]
    beta = gb[channels:]
    gate = np.float32(2.0) * _numpy_sigmoid_f32(gamma_raw)
    return np.asarray(h * gate[None, :] + beta[None, :], dtype=np.float32)


def _numpy_gru_one_dir(
    x: npt.NDArray[np.float32],
    w_ih: npt.NDArray[np.float32],
    w_hh: npt.NDArray[np.float32],
    b_ih: npt.NDArray[np.float32],
    b_hh: npt.NDArray[np.float32],
    *,
    reverse: bool,
) -> npt.NDArray[np.float32]:
    """Exact fp32 1-layer unidirectional GRU matching PyTorch nn.GRU gate order [r, z, n]."""
    seq_len = int(x.shape[0])
    h_dim = int(w_hh.shape[1])
    gi_all = np.asarray(x @ w_ih.T + b_ih, dtype=np.float32)  # [L, 3H]
    out = np.empty((seq_len, h_dim), dtype=np.float32)
    h = np.zeros((h_dim,), dtype=np.float32)
    steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
    for t in steps:
        gi = gi_all[t]
        gh = np.asarray(h @ w_hh.T + b_hh, dtype=np.float32)
        r = _numpy_sigmoid_f32(gi[:h_dim] + gh[:h_dim])
        z = _numpy_sigmoid_f32(gi[h_dim : 2 * h_dim] + gh[h_dim : 2 * h_dim])
        n = np.tanh(gi[2 * h_dim :] + r * gh[2 * h_dim :]).astype(np.float32, copy=False)
        h = np.asarray((np.float32(1.0) - z) * n + z * h, dtype=np.float32)
        out[t] = h
    return out


def _numpy_bidir_gru(
    x: npt.NDArray[np.float32],
    gru: PvtopoBiGruView,
) -> npt.NDArray[np.float32]:
    y_fwd = _numpy_gru_one_dir(
        x, gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0, reverse=False
    )
    y_bwd = _numpy_gru_one_dir(
        x,
        gru.weight_ih_l0_reverse,
        gru.weight_hh_l0_reverse,
        gru.bias_ih_l0_reverse,
        gru.bias_hh_l0_reverse,
        reverse=True,
    )
    return np.concatenate([y_fwd, y_bwd], axis=1)


def _numpy_loc10_head(
    h: npt.NDArray[np.float32],
    loc_head: PvtopoLocHeadView,
    lineage_tax6: int,
    eps: float,
    *,
    use_loc_global_ctx: bool = False,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Pure-NumPy decoupled LOC10 + MemAssoc4 head returning (loc10_logits[10], mem4_logits[4], attn[L, 10])."""
    attn_logits = np.asarray(
        h @ loc_head.attn_proj_weight.T + loc_head.attn_proj_bias, dtype=np.float32
    )  # [L, 10]
    shifted = attn_logits - np.max(attn_logits, axis=0, keepdims=True)
    exp_w = np.exp(shifted).astype(np.float32, copy=False)
    attn = np.asarray(exp_w / np.maximum(np.sum(exp_w, axis=0, keepdims=True), np.float32(1.0e-38)), dtype=np.float32)

    g_mean = h.mean(axis=0, dtype=np.float32)
    g_max = h.max(axis=0).astype(np.float32, copy=False)
    pooled = np.asarray(attn.T @ h, dtype=np.float32)  # [10, D]
    tax6_oh = np.zeros((LINEAGE_TAX6_CHANNELS,), dtype=np.float32)
    tax6_oh[int(lineage_tax6)] = np.float32(1.0)
    tax_mat = np.broadcast_to(tax6_oh, (PVTOPO_NUM_LOC_CLASSES, LINEAGE_TAX6_CHANNELS))
    if use_loc_global_ctx:
        gm_mat = np.broadcast_to(g_mean, (PVTOPO_NUM_LOC_CLASSES, g_mean.shape[0]))
        gx_mat = np.broadcast_to(g_max, (PVTOPO_NUM_LOC_CLASSES, g_max.shape[0]))
        loc_in = np.concatenate([pooled, gm_mat, gx_mat, tax_mat], axis=1)  # [10, 3*D + 6]
    else:
        loc_in = np.concatenate([pooled, tax_mat], axis=1)  # [10, D + 6]
    loc_lin = np.asarray(loc_in @ loc_head.loc_fc1_weight.T + loc_head.loc_fc1_bias, dtype=np.float32)
    loc_h = _numpy_gelu_exact(
        _numpy_layer_norm(loc_lin, loc_head.loc_ln_weight, loc_head.loc_ln_bias, eps)
    )
    loc10_logits = np.asarray(
        np.sum(loc_h * loc_head.loc_out_weight, axis=1) + loc_head.loc_out_bias, dtype=np.float32
    )

    mem_in = np.concatenate([g_mean, g_max, tax6_oh], axis=0)
    mem_lin = np.asarray(mem_in @ loc_head.mem_fc1_weight.T + loc_head.mem_fc1_bias, dtype=np.float32)
    mem_h = _numpy_gelu_exact(
        _numpy_layer_norm(mem_lin[None, :], loc_head.mem_ln_weight, loc_head.mem_ln_bias, eps)[0]
    )
    mem4_logits = np.asarray(
        mem_h @ loc_head.mem_fc2_weight.T + loc_head.mem_fc2_bias, dtype=np.float32
    )
    return loc10_logits, mem4_logits, attn


def compute_loc10_motif_spans_numpy(
    attn_weights: npt.NDArray[np.float32],
    loc10_probs: npt.NDArray[np.float32],
    lineage_tax6: int,
    *,
    window_aa: int = PVTOPO_MOTIF_WINDOW_AA,
    threshold: float = PVTOPO_LOC_MOTIF_THRESHOLD,
) -> list[tuple[int, int] | None]:
    """Pure-NumPy deterministic W_eff = min(15, L) 1-based closed motif spans (smallest-index tie break)."""
    seq_len = int(attn_weights.shape[0])
    tax_row = LOC10_TAX_MASK[int(lineage_tax6)]
    if seq_len == 0:
        return [None] * PVTOPO_NUM_LOC_CLASSES
    w_eff = min(int(window_aa), seq_len)
    spans: list[tuple[int, int] | None] = []
    for c in range(PVTOPO_NUM_LOC_CLASSES):
        if tax_row[c] == 0 or float(loc10_probs[c]) < threshold:
            spans.append(None)
            continue
        col = attn_weights[:, c].astype(np.float64, copy=False)
        cs = np.empty(seq_len + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(col, out=cs[1:])
        best_i = 0
        best_sum = float(cs[w_eff] - cs[0])
        for i in range(1, seq_len - w_eff + 1):
            win_sum = float(cs[i + w_eff] - cs[i])
            if win_sum > best_sum:
                best_sum = win_sum
                best_i = i
        spans.append((best_i + 1, best_i + w_eff))
    return spans


def _numpy_forward_member(
    member: PvtopoMemberView,
    features: npt.NDArray[np.float32],
    header: PvtopoHeader,
    lineage_tax6: int,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Pure-NumPy fp32 forward pass returning (emissions[L,23], loc10_logits[10], mem4_logits[4], attn[L,10])."""
    seq_len = int(features.shape[0])
    channels = header.channels

    x_k3 = _numpy_stem_conv_blis(features, member.stem_k3_weight, member.stem_k3_bias)
    x_k9 = _numpy_stem_conv_blis(features, member.stem_k9_weight, member.stem_k9_bias)
    x = np.concatenate([x_k3, x_k9], axis=1)
    x = _numpy_gelu_exact(
        _numpy_layer_norm(x, member.stem_ln_weight, member.stem_ln_bias, header.layer_norm_eps)
    )

    k_blk = header.kernel_size
    half_k = (k_blk - 1) // 2
    for block, dilation in zip(member.blocks, header.active_dilations, strict=True):
        h = np.broadcast_to(block.dwconv_bias, (seq_len, channels)).copy()
        for tap in range(k_blk):
            shift = (tap - half_k) * dilation
            w_tap = block.dwconv_weight[tap]
            if shift >= 0:
                n_valid = seq_len - shift
                if n_valid > 0:
                    h[:n_valid] += x[shift:] * w_tap
            else:
                offset = -shift
                n_valid = seq_len - offset
                if n_valid > 0:
                    h[offset:] += x[:n_valid] * w_tap
        h = _numpy_layer_norm(h, block.ln_weight, block.ln_bias, header.layer_norm_eps)
        h = _numpy_gelu_exact(_numpy_matmul_blis(h, block.pw1_weight, block.pw1_bias))
        h = _numpy_matmul_blis(h, block.pw2_weight, block.pw2_bias)
        if block.global_ctx is not None:
            h = _numpy_global_ctx_film(h, block.global_ctx, header.layer_norm_eps)
        x = x + h

    if member.gru is not None:
        x = _numpy_bidir_gru(x, member.gru)

    trunk_h = _numpy_layer_norm(x, member.out_ln_weight, member.out_ln_bias, header.layer_norm_eps)
    emissions = np.asarray(trunk_h @ member.head_weight.T + member.head_bias, dtype=np.float32)
    loc10_logits, mem4_logits, attn = _numpy_loc10_head(
        trunk_h,
        member.loc_head,
        lineage_tax6,
        header.layer_norm_eps,
        use_loc_global_ctx=header.use_loc_global_ctx,
    )
    return emissions, loc10_logits, mem4_logits, attn


def _numpy_masked_lse_axis(
    scores: npt.NDArray[np.float32],
    valid: npt.NDArray[np.bool_],
    axis: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    any_valid: npt.NDArray[np.bool_] = np.any(valid, axis=axis)
    safe = np.where(valid, scores, _NEG_INF_F32)
    max_vals = np.max(safe, axis=axis, keepdims=True)
    shifted = np.where(valid, safe - max_vals, _NEG_INF_F32)
    exp_sum = np.maximum(np.sum(np.exp(shifted), axis=axis), np.float32(1.0e-38))
    lse = np.squeeze(max_vals, axis=axis) + np.log(exp_sum)
    out = np.where(any_valid, lse, np.float32(0.0)).astype(np.float32, copy=False)
    return out, any_valid


def _numpy_grammar_bools(
    header: PvtopoHeader,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    s = header.num_states
    start_allowed = np.array(
        [bool((header.legal_start_mask >> i) & 1) for i in range(s)], dtype=np.bool_
    )
    end_allowed = np.array(
        [bool((header.legal_end_mask >> i) & 1) for i in range(s)], dtype=np.bool_
    )
    trans_allowed = np.array(
        [[bool((header.next_state_masks[u] >> v) & 1) for v in range(s)] for u in range(s)],
        dtype=np.bool_,
    )
    return start_allowed, end_allowed, trans_allowed


def _numpy_expand_crf_spec(
    start_allowed: npt.NDArray[np.bool_],
    end_allowed: npt.NDArray[np.bool_],
    trans_allowed: npt.NDArray[np.bool_],
    min_tm_duration_aa: int,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    """Expands 13-, 18-, or 23-state CRF into duration-tied semi-Markov state space for AlphaTM D_min."""
    num_base = int(start_allowed.shape[0])
    if min_tm_duration_aa <= 1:
        return np.arange(num_base, dtype=np.int64), start_allowed, end_allowed, trans_allowed

    d_min = int(min_tm_duration_aa)
    if num_base == NUM_CRF_STATES:
        tm_a = int(CrfState.ALPHA_TM_IN_TO_OUT)
        tm_b = int(CrfState.ALPHA_TM_OUT_TO_IN)
    elif num_base == NUM_STATE18_STATES:
        tm_a = int(State18.ALPHA_TM_IN_TO_OUT)
        tm_b = int(State18.ALPHA_TM_OUT_TO_IN)
    elif num_base == NUM_LATENT_CRF_STATES:
        tm_a = _LATENT_ALPHA_TM_IN_TO_OUT
        tm_b = _LATENT_ALPHA_TM_OUT_TO_IN
    else:
        raise ValueError(f"Unsupported CRF state count for duration expansion: {num_base}")

    exp_to_base = list(range(num_base))
    tm_a_steps = [tm_a]
    for _ in range(1, d_min):
        tm_a_steps.append(len(exp_to_base))
        exp_to_base.append(tm_a)
    tm_b_steps = [tm_b]
    for _ in range(1, d_min):
        tm_b_steps.append(len(exp_to_base))
        exp_to_base.append(tm_b)

    num_exp = len(exp_to_base)
    s_exp = np.zeros((num_exp,), dtype=np.bool_)
    e_exp = np.zeros((num_exp,), dtype=np.bool_)
    t_exp = np.zeros((num_exp, num_exp), dtype=np.bool_)

    for b in range(num_base):
        s_exp[b] = bool(start_allowed[b])
        if b not in (tm_a, tm_b):
            e_exp[b] = bool(end_allowed[b])
    e_exp[tm_a_steps[-1]] = bool(end_allowed[tm_a])
    e_exp[tm_b_steps[-1]] = bool(end_allowed[tm_b])

    for u in range(num_base):
        if u in (tm_a, tm_b):
            continue
        for v in range(num_base):
            if bool(trans_allowed[u, v]):
                t_exp[u, v] = True

    for tm_base, steps in ((tm_a, tm_a_steps), (tm_b, tm_b_steps)):
        if bool(trans_allowed[tm_base, tm_base]):
            for k in range(d_min - 1):
                t_exp[steps[k], steps[k + 1]] = True
            t_exp[steps[-1], steps[-1]] = True
        for v in range(num_base):
            if v != tm_base and bool(trans_allowed[tm_base, v]):
                t_exp[steps[-1], v] = True

    return np.asarray(exp_to_base, dtype=np.int64), s_exp, e_exp, t_exp


def _numpy_crf_viterbi(
    emissions: npt.NDArray[np.float32],
    start_scores: npt.NDArray[np.float32],
    end_scores: npt.NDArray[np.float32],
    transitions: npt.NDArray[np.float32],
    start_allowed: npt.NDArray[np.bool_],
    end_allowed: npt.NDArray[np.bool_],
    trans_allowed: npt.NDArray[np.bool_],
    *,
    min_tm_duration_aa: int = 1,
) -> list[int]:
    exp_to_base, s_al, e_al, t_al = _numpy_expand_crf_spec(
        start_allowed, end_allowed, trans_allowed, min_tm_duration_aa
    )
    if min_tm_duration_aa > 1:
        emit_e = emissions[:, exp_to_base]
        start_e = start_scores[exp_to_base]
        end_e = end_scores[exp_to_base]
        trans_e = transitions[np.ix_(exp_to_base, exp_to_base)]
    else:
        emit_e, start_e, end_e, trans_e = emissions, start_scores, end_scores, transitions

    seq_len, num_states = emit_e.shape
    neg_inf = np.full((num_states,), _NEG_INF_F32, dtype=np.float32)
    neg_ss = np.full((num_states, num_states), _NEG_INF_F32, dtype=np.float32)
    valid = s_al.copy()
    score = np.where(valid, start_e + emit_e[0], neg_inf)
    backpointers = np.zeros((seq_len, num_states), dtype=np.int64)

    for t in range(1, seq_len):
        cand = score[:, None] + trans_e + emit_e[t][None, :]
        cand_v = valid[:, None] & t_al
        safe = np.where(cand_v, cand, neg_ss)
        best_prev = np.argmax(safe, axis=0)
        best_scores = safe[best_prev, np.arange(num_states)]
        next_valid = np.any(cand_v, axis=0)
        score = np.where(next_valid, best_scores, neg_inf)
        valid = next_valid
        backpointers[t] = best_prev

    final_valid = valid & e_al
    if not bool(np.any(final_valid)):
        raise ValueError("No legal end state reachable during pure-NumPy Viterbi decode")
    final_scores = np.where(final_valid, score + end_e, neg_inf)
    curr = int(np.argmax(final_scores))
    rev_path = [int(exp_to_base[curr])]
    for t in range(seq_len - 1, 0, -1):
        curr = int(backpointers[t, curr])
        rev_path.append(int(exp_to_base[curr]))
    rev_path.reverse()
    return rev_path


def _numpy_crf_marginals(
    emissions: npt.NDArray[np.float32],
    start_scores: npt.NDArray[np.float32],
    end_scores: npt.NDArray[np.float32],
    transitions: npt.NDArray[np.float32],
    start_allowed: npt.NDArray[np.bool_],
    end_allowed: npt.NDArray[np.bool_],
    trans_allowed: npt.NDArray[np.bool_],
    *,
    temperature: float,
    min_tm_duration_aa: int = 1,
) -> tuple[npt.NDArray[np.float32], float]:
    num_base = int(emissions.shape[1])
    exp_to_base, s_al, e_al, t_al = _numpy_expand_crf_spec(
        start_allowed, end_allowed, trans_allowed, min_tm_duration_aa
    )
    inv_t = np.float32(1.0 / temperature)
    emit_b = (emissions * inv_t).astype(np.float32, copy=False)
    start_b = (start_scores * inv_t).astype(np.float32, copy=False)
    end_b = (end_scores * inv_t).astype(np.float32, copy=False)
    trans_b = (transitions * inv_t).astype(np.float32, copy=False)

    if min_tm_duration_aa > 1:
        emit_s = emit_b[:, exp_to_base]
        start_s = start_b[exp_to_base]
        end_s = end_b[exp_to_base]
        trans_s = trans_b[np.ix_(exp_to_base, exp_to_base)]
    else:
        emit_s, start_s, end_s, trans_s = emit_b, start_b, end_b, trans_b

    seq_len, num_states = emit_s.shape
    zeros_s = np.zeros((num_states,), dtype=np.float32)
    alpha = np.zeros((seq_len, num_states), dtype=np.float32)
    alpha_v = np.zeros((seq_len, num_states), dtype=np.bool_)

    alpha_v[0] = s_al
    alpha[0] = np.where(s_al, start_s + emit_s[0], zeros_s)
    for t in range(1, seq_len):
        cand = alpha[t - 1][:, None] + trans_s + emit_s[t][None, :]
        cand_v = alpha_v[t - 1][:, None] & t_al
        alpha[t], alpha_v[t] = _numpy_masked_lse_axis(cand, cand_v, axis=0)

    last_v = alpha_v[seq_len - 1] & e_al
    log_z_arr, end_any = _numpy_masked_lse_axis(alpha[seq_len - 1] + end_s, last_v, axis=0)
    if not bool(end_any):
        raise ValueError("No legal end state reachable during pure-NumPy Forward-Backward")
    log_z = float(log_z_arr)

    post_exp = np.zeros((seq_len, num_states), dtype=np.float32)
    beta_next = zeros_s
    beta_next_v = np.zeros((num_states,), dtype=np.bool_)
    for t in range(seq_len - 1, -1, -1):
        if t == seq_len - 1:
            beta_cur = np.where(e_al, end_s, zeros_s)
            beta_cur_v = e_al
        else:
            cand_b = trans_s + (emit_s[t + 1] + beta_next)[None, :]
            cand_bv = t_al & beta_next_v[None, :]
            beta_cur, beta_cur_v = _numpy_masked_lse_axis(cand_b, cand_bv, axis=1)

        st_v = alpha_v[t] & beta_cur_v
        if bool(np.any(st_v)):
            joint_log = alpha[t] + beta_cur
            safe_joint = np.where(st_v, joint_log, _NEG_INF_F32)
            row_max = np.max(safe_joint)
            shifted = np.where(st_v, safe_joint - row_max, _NEG_INF_F32)
            weights = np.where(st_v, np.exp(shifted), zeros_s)
            row_sum = np.maximum(np.sum(weights), np.float32(1.0e-38))
            post_exp[t] = np.where(st_v, weights / row_sum, zeros_s)
        beta_next = beta_cur
        beta_next_v = beta_cur_v

    if min_tm_duration_aa <= 1:
        return post_exp, log_z

    post_base = np.zeros((seq_len, num_base), dtype=np.float32)
    for e_idx, b_idx in enumerate(exp_to_base.tolist()):
        post_base[:, b_idx] += post_exp[:, e_idx]
    return post_base, log_z


def _numpy_collapse_marginals_latent23_to_state18(
    post_23: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    seq_len = int(post_23.shape[0])
    out = np.zeros((seq_len, NUM_STATE18_STATES), dtype=np.float32)
    for l23_idx, s18_idx in enumerate(LATENT23_TO_STATE18):
        out[:, s18_idx] += post_23[:, l23_idx]
    return out


def _numpy_collapse_marginals_state18_to_canon13(
    post_18: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    seq_len = int(post_18.shape[0])
    c13 = np.zeros((seq_len, NUM_CRF_STATES), dtype=np.float32)
    for s18_idx, c13_idx in enumerate(STATE18_TO_CANON13):
        c13[:, c13_idx] += post_18[:, s18_idx]
    cs5 = np.ascontiguousarray(post_18[:, list(STATE18_CS_INDICES)], dtype=np.float32)
    assert cs5.shape == (seq_len, NUM_CS_STATES)
    return c13, cs5


def _numpy_posterior_viterbi_state18(
    posteriors_s18: npt.NDArray[np.float32],
    *,
    min_tm_duration_aa: int,
) -> tuple[list[int], list[int]]:
    """Gauge-invariant 18-state (*_CS-preserving) semi-Markov Posterior-Viterbi -> (canon13_path, state18_path)."""
    start_al = np.array(
        [((STATE18_LEGAL_START_MASK >> s) & 1) != 0 for s in range(NUM_STATE18_STATES)],
        dtype=np.bool_,
    )
    end_al = np.array(
        [((STATE18_LEGAL_END_MASK >> s) & 1) != 0 for s in range(NUM_STATE18_STATES)],
        dtype=np.bool_,
    )
    trans_al = np.array(
        [
            [((STATE18_NEXT_STATE_MASKS[u] >> v) & 1) != 0 for v in range(NUM_STATE18_STATES)]
            for u in range(NUM_STATE18_STATES)
        ],
        dtype=np.bool_,
    )
    log_post = np.log(np.maximum(posteriors_s18, _POSTERIOR_LOG_FLOOR_F32)).astype(
        np.float32, copy=False
    )
    zeros_s = np.zeros((NUM_STATE18_STATES,), dtype=np.float32)
    zeros_ss = np.zeros((NUM_STATE18_STATES, NUM_STATE18_STATES), dtype=np.float32)
    path18 = _numpy_crf_viterbi(
        log_post,
        zeros_s,
        zeros_s,
        zeros_ss,
        start_al,
        end_al,
        trans_al,
        min_tm_duration_aa=min_tm_duration_aa,
    )
    path13 = [STATE18_TO_CANON13[s] for s in path18]
    return path13, path18


def _numpy_forward_log_z_only(
    emit_s: npt.NDArray[np.float32],
    start_s: npt.NDArray[np.float32],
    end_s: npt.NDArray[np.float32],
    trans_s: npt.NDArray[np.float32],
    s_al: npt.NDArray[np.bool_],
    e_al: npt.NDArray[np.bool_],
    t_al: npt.NDArray[np.bool_],
) -> tuple[float, bool]:
    seq_len, num_states = emit_s.shape
    zeros_s = np.zeros((num_states,), dtype=np.float32)
    prev_v = s_al.copy()
    prev_a = np.where(prev_v, start_s + emit_s[0], zeros_s)
    for t in range(1, seq_len):
        cand = prev_a[:, None] + trans_s + emit_s[t][None, :]
        cand_v = prev_v[:, None] & t_al
        prev_a, prev_v = _numpy_masked_lse_axis(cand, cand_v, axis=0)
    last_v = prev_v & e_al
    lz, valid = _numpy_masked_lse_axis(prev_a + end_s, last_v, axis=0)
    return float(lz), bool(valid)


def _numpy_is_canonical_latent23_subgraph(header: PvtopoHeader) -> bool:
    if (header.legal_start_mask & ~_CANONICAL_LATENT23_START_MASK) != 0:
        return False
    if (header.legal_end_mask & ~_CANONICAL_LATENT23_END_MASK) != 0:
        return False
    return all(
        (mask & ~cmask) == 0
        for mask, cmask in zip(
            header.next_state_masks, _CANONICAL_LATENT23_NEXT_STATE_MASKS, strict=True
        )
    )


def _numpy_class_automaton_spec_latent23(
    start_allowed: npt.NDArray[np.bool_],
    end_allowed: npt.NDArray[np.bool_],
    trans_allowed: npt.NDArray[np.bool_],
    min_tm_duration_aa: int,
    protein_class: TopoProteinClass,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    def _subset(
        states: list[int], allowed_starts: set[int]
    ) -> tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
    ]:
        k = len(states)
        s_m = np.array(
            [bool(start_allowed[b]) and (b in allowed_starts) for b in states], dtype=np.bool_
        )
        e_m = np.array([bool(end_allowed[b]) for b in states], dtype=np.bool_)
        t_m = np.zeros((k, k), dtype=np.bool_)
        for i, u in enumerate(states):
            for j, v in enumerate(states):
                if bool(trans_allowed[u, v]):
                    t_m[i, j] = True
        return np.asarray(states, dtype=np.int64), s_m, e_m, t_m

    s = LatentCrfState
    if protein_class is TopoProteinClass.GLOBULAR:
        return _subset([0, 1, 2, 3], {0, 1, 2, 3})
    if protein_class is TopoProteinClass.SEC_SPI:
        return _subset(
            [int(s.SP_N), int(s.SP_H), int(s.SP_C), int(s.SP_CS), 1, 2], {int(s.SP_N)}
        )
    if protein_class is TopoProteinClass.SEC_SPII:
        return _subset([int(s.LIPO_N), int(s.LIPO_H), int(s.LIPO_CS), 1], {int(s.LIPO_N)})
    if protein_class is TopoProteinClass.TAT:
        return _subset(
            [int(s.TAT_N), int(s.TAT_H), int(s.TAT_C), int(s.TAT_CS), 1], {int(s.TAT_N)}
        )
    if protein_class is TopoProteinClass.MTP:
        return _subset([int(s.MTP_BODY), int(s.MTP_CS), 0, 1], {int(s.MTP_BODY)})
    if protein_class is TopoProteinClass.CTP:
        return _subset([int(s.CTP_BODY), int(s.CTP_CS), 0, 1], {int(s.CTP_BODY)})

    tm_a = _LATENT_ALPHA_TM_IN_TO_OUT
    tm_b = _LATENT_ALPHA_TM_OUT_TO_IN
    beta_a = _LATENT_BETA_OMP_IN_TO_OUT
    beta_b = _LATENT_BETA_OMP_OUT_TO_IN

    if protein_class is TopoProteinClass.ALPHA_TM:
        d_min = int(min_tm_duration_aa)
        pre_bases = [0, 1, *range(8, NUM_LATENT_CRF_STATES)]
        e2b: list[int] = list(pre_bases)
        pre_idx = {b: i for i, b in enumerate(pre_bases)}
        tm_a_idx: list[int] = []
        for _ in range(d_min):
            tm_a_idx.append(len(e2b))
            e2b.append(tm_a)
        tm_b_idx: list[int] = []
        for _ in range(d_min):
            tm_b_idx.append(len(e2b))
            e2b.append(tm_b)
        post0 = len(e2b)
        e2b.append(0)
        post1 = len(e2b)
        e2b.append(1)
        post_idx = {0: post0, 1: post1}

        n_st = len(e2b)
        s_m = np.zeros((n_st,), dtype=np.bool_)
        e_m = np.zeros((n_st,), dtype=np.bool_)
        t_m = np.zeros((n_st, n_st), dtype=np.bool_)

        for b, idx in pre_idx.items():
            s_m[idx] = bool(start_allowed[b])
        s_m[tm_a_idx[0]] = bool(start_allowed[tm_a])
        s_m[tm_b_idx[0]] = bool(start_allowed[tm_b])
        e_m[tm_a_idx[-1]] = bool(end_allowed[tm_a])
        e_m[tm_b_idx[-1]] = bool(end_allowed[tm_b])
        e_m[post0] = bool(end_allowed[0])
        e_m[post1] = bool(end_allowed[1])

        for u_b, u_i in pre_idx.items():
            for v_b, v_i in pre_idx.items():
                if bool(trans_allowed[u_b, v_b]):
                    t_m[u_i, v_i] = True
            if bool(trans_allowed[u_b, tm_a]):
                t_m[u_i, tm_a_idx[0]] = True
            if bool(trans_allowed[u_b, tm_b]):
                t_m[u_i, tm_b_idx[0]] = True
        for tm_base, steps in ((tm_a, tm_a_idx), (tm_b, tm_b_idx)):
            if bool(trans_allowed[tm_base, tm_base]):
                for k in range(d_min - 1):
                    t_m[steps[k], steps[k + 1]] = True
                t_m[steps[-1], steps[-1]] = True
            for v_b, v_i in post_idx.items():
                if bool(trans_allowed[tm_base, v_b]):
                    t_m[steps[-1], v_i] = True
        for u_b, u_i in post_idx.items():
            for v_b, v_i in post_idx.items():
                if bool(trans_allowed[u_b, v_b]):
                    t_m[u_i, v_i] = True
            if bool(trans_allowed[u_b, tm_a]):
                t_m[u_i, tm_a_idx[0]] = True
            if bool(trans_allowed[u_b, tm_b]):
                t_m[u_i, tm_b_idx[0]] = True
        return np.asarray(e2b, dtype=np.int64), s_m, e_m, t_m

    pre_beta_bases = [2, 3, int(s.SP_N), int(s.SP_H), int(s.SP_C), int(s.SP_CS)]
    e2b = [*pre_beta_bases, beta_a, beta_b, 2, 3]
    pre_idx = {b: i for i, b in enumerate(pre_beta_bases)}
    beta_off = len(pre_beta_bases)
    beta_idx = {beta_a: beta_off, beta_b: beta_off + 1}
    post_idx = {2: beta_off + 2, 3: beta_off + 3}
    n_st = len(e2b)
    s_m = np.zeros((n_st,), dtype=np.bool_)
    e_m = np.zeros((n_st,), dtype=np.bool_)
    t_m = np.zeros((n_st, n_st), dtype=np.bool_)
    for b, idx in pre_idx.items():
        s_m[idx] = bool(start_allowed[b])
    for b, idx in beta_idx.items():
        s_m[idx] = bool(start_allowed[b])
        e_m[idx] = bool(end_allowed[b])
    for b, idx in post_idx.items():
        e_m[idx] = bool(end_allowed[b])
    for u_b, u_i in pre_idx.items():
        for v_b, v_i in pre_idx.items():
            if bool(trans_allowed[u_b, v_b]):
                t_m[u_i, v_i] = True
        for v_b, v_i in beta_idx.items():
            if bool(trans_allowed[u_b, v_b]):
                t_m[u_i, v_i] = True
    for u_b, u_i in beta_idx.items():
        for v_b, v_i in beta_idx.items():
            if bool(trans_allowed[u_b, v_b]):
                t_m[u_i, v_i] = True
        for v_b, v_i in post_idx.items():
            if bool(trans_allowed[u_b, v_b]):
                t_m[u_i, v_i] = True
    for u_b, u_i in post_idx.items():
        for v_b, v_i in post_idx.items():
            if bool(trans_allowed[u_b, v_b]):
                t_m[u_i, v_i] = True
        for v_b, v_i in beta_idx.items():
            if bool(trans_allowed[u_b, v_b]):
                t_m[u_i, v_i] = True
    return np.asarray(e2b, dtype=np.int64), s_m, e_m, t_m


def _numpy_crf_class_posteriors(
    emissions: npt.NDArray[np.float32],
    start_scores: npt.NDArray[np.float32],
    end_scores: npt.NDArray[np.float32],
    transitions: npt.NDArray[np.float32],
    start_allowed: npt.NDArray[np.bool_],
    end_allowed: npt.NDArray[np.bool_],
    trans_allowed: npt.NDArray[np.bool_],
    *,
    header: PvtopoHeader,
    temperature: float,
) -> npt.NDArray[np.float32]:
    if not _numpy_is_canonical_latent23_subgraph(header):
        raise ValueError(
            "Pure-NumPy PVTOPO05 class posteriors require a graph-disjoint subgraph of CrfGrammar.latent23()"
        )
    inv_t = np.float32(1.0 / temperature)
    emit_b = (emissions * inv_t).astype(np.float32, copy=False)
    start_b = (start_scores * inv_t).astype(np.float32, copy=False)
    end_b = (end_scores * inv_t).astype(np.float32, copy=False)
    trans_b = (transitions * inv_t).astype(np.float32, copy=False)

    log_zs = np.zeros((len(TopoProteinClass),), dtype=np.float32)
    valids = np.zeros((len(TopoProteinClass),), dtype=np.bool_)
    for cls in TopoProteinClass:
        e2b, s_m, e_m, t_m = _numpy_class_automaton_spec_latent23(
            start_allowed, end_allowed, trans_allowed, header.min_tm_duration_aa, cls
        )
        lz, ok = _numpy_forward_log_z_only(
            emit_b[:, e2b],
            start_b[e2b],
            end_b[e2b],
            trans_b[np.ix_(e2b, e2b)],
            s_m,
            e_m,
            t_m,
        )
        log_zs[int(cls)] = np.float32(lz)
        valids[int(cls)] = ok

    if not bool(np.any(valids)):
        raise ValueError("No legal CRF path reachable during pure-NumPy class posterior calculation")
    safe = np.where(valids, log_zs, _NEG_INF_F32)
    max_lz = np.max(safe)
    shifted = np.where(valids, safe - max_lz, _NEG_INF_F32)
    weights = np.where(valids, np.exp(shifted), np.float32(0.0)).astype(np.float32, copy=False)
    denom = np.maximum(np.sum(weights), np.float32(1.0e-38))
    return np.asarray(weights / denom, dtype=np.float32)


def _predict_primary_class_from_canon13_path(path: list[int]) -> TopoProteinClass:
    if not path:
        return TopoProteinClass.GLOBULAR
    if any(s in _CANON_BETA_OMP_STATES for s in path):
        return TopoProteinClass.BETA_OMP
    if any(s in _CANON_ALPHA_TM_STATES for s in path):
        return TopoProteinClass.ALPHA_TM
    first = path[0]
    if first in _CANON_SORTING_STATES:
        return SORTING_STATE_TO_CLASS[CrfState(first)]
    return TopoProteinClass.GLOBULAR


@dataclass(frozen=True)
class EnsembleInferenceOutput:
    """Complete deterministic output of single-member or multi-member PVTOPO05 inference."""

    emissions_f32: npt.NDArray[np.float32]  # [L, 23]
    viterbi_path: list[int]  # [L] canonical 13-state path (0..12)
    viterbi_path_state18: list[int]  # [L] gauge-invariant 18-state path (0..17)
    viterbi_path_latent23: list[int]  # [L] raw 23-state latent path (only populated for K=1)
    log_z: float
    state_posteriors_f32: npt.NDArray[np.float32]  # [L, 13] canonical posteriors (re-collapsed *_Body + *_CS)
    cs_posteriors_f32: npt.NDArray[np.float32]  # [L, 5] separate *_CS posteriors
    state_posteriors_state18_f32: npt.NDArray[np.float32]  # [L, 18] gauge-invariant 18-state posteriors
    state_posteriors_latent23_f32: npt.NDArray[np.float32]  # [L, 23] raw latent posteriors
    predicted_class: TopoProteinClass
    temperature: float
    class_posteriors_f32: npt.NDArray[np.float32]  # [8]
    class_confidence: float
    loc10_probs_f32: npt.NDArray[np.float32]  # [10] calibrated & taxonomy-masked sigmoids
    mem_assoc4_probs_f32: npt.NDArray[np.float32]  # [4] calibrated sigmoids
    loc10_attn_weights_f32: npt.NDArray[np.float32]  # [L, 10] ensemble-averaged attention maps
    motif_spans: list[tuple[int, int] | None]  # [10] 1-based closed [start, end] or None


def numpy_infer_pvtopo(
    model: MmapPvtopoModel,
    features: npt.NDArray[Any],
    *,
    regime_index: int,
    lineage_tax6: int | None = None,
) -> EnsembleInferenceOutput:
    """Standalone pure-NumPy zero-PyTorch PVTOPO05 inference directly over a validated MmapPvtopoModel."""
    header = model.header
    feats = np.ascontiguousarray(features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[0] < 1 or feats.shape[1] != header.input_dim:
        raise ValueError(
            f"Expected features shape [L>=1, {header.input_dim}], got {feats.shape}"
        )
    if not bool(np.all(np.isfinite(feats))):
        raise ValueError("Input features contain non-finite float32 values")
    if regime_index < 0 or regime_index >= 4:
        raise ValueError(f"regime_index must be in 0..3, got {regime_index}")

    inferred_tax6 = int(np.argmax(feats[0, SLICE_TAX6_V5]))
    eff_tax6 = inferred_tax6 if lineage_tax6 is None else int(lineage_tax6)
    if eff_tax6 < 0 or eff_tax6 >= LINEAGE_TAX6_CHANNELS:
        raise ValueError(f"lineage_tax6 out of range: {eff_tax6}")

    k_members = len(model.members)
    inv_k = np.float32(1.0 / float(k_members))
    seq_len = int(feats.shape[0])
    start_allowed, end_allowed, trans_allowed = _numpy_grammar_bools(header)
    crf_temp = float(header.crf_temperatures_f32[regime_index])
    loc_temps = np.asarray(header.loc10_temperatures_f32[regime_index], dtype=np.float32)
    mem_temps = np.asarray(header.memassoc4_temperatures_f32[regime_index], dtype=np.float32)
    tax_mask = np.asarray(LOC10_TAX_MASK[eff_tax6], dtype=np.float32)

    emissions_sum = np.zeros((seq_len, header.num_states), dtype=np.float32)
    post_l23_sum = np.zeros((seq_len, header.num_states), dtype=np.float32)
    post_s18_sum = np.zeros((seq_len, NUM_STATE18_STATES), dtype=np.float32)
    cls_post_sum = np.zeros((8,), dtype=np.float32)
    loc10_prob_sum = np.zeros((PVTOPO_NUM_LOC_CLASSES,), dtype=np.float32)
    mem4_prob_sum = np.zeros((PVTOPO_NUM_MEM_ASSOC,), dtype=np.float32)
    attn_sum = np.zeros((seq_len, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    log_z_sum = 0.0
    viterbi_path_l23: list[int] = []

    for member in model.members:
        m_emit, m_loc_z, m_mem_z, m_attn = _numpy_forward_member(member, feats, header, eff_tax6)
        emissions_sum += m_emit

        # O(1) learned 6x23 LineageTax6 bias added strictly to CRF start potentials (scaled by 1/T inside DP).
        start_eff = np.where(
            start_allowed,
            member.crf_start_scores + member.crf_tax_bias[eff_tax6],
            np.float32(0.0),
        ).astype(np.float32, copy=False)

        m_post_l23, m_log_z = _numpy_crf_marginals(
            m_emit,
            start_eff,
            member.crf_end_scores,
            member.crf_transitions,
            start_allowed,
            end_allowed,
            trans_allowed,
            temperature=crf_temp,
            min_tm_duration_aa=header.min_tm_duration_aa,
        )
        post_l23_sum += m_post_l23
        post_s18_sum += _numpy_collapse_marginals_latent23_to_state18(m_post_l23)
        log_z_sum += m_log_z

        m_cls_post = _numpy_crf_class_posteriors(
            m_emit,
            start_eff,
            member.crf_end_scores,
            member.crf_transitions,
            start_allowed,
            end_allowed,
            trans_allowed,
            header=header,
            temperature=crf_temp,
        )
        cls_post_sum += m_cls_post

        loc10_prob_sum += _numpy_sigmoid_f32(m_loc_z / loc_temps)
        mem4_prob_sum += _numpy_sigmoid_f32(m_mem_z / mem_temps)
        attn_sum += m_attn

        if k_members == 1:
            viterbi_path_l23 = _numpy_crf_viterbi(
                m_emit,
                start_eff,
                member.crf_end_scores,
                member.crf_transitions,
                start_allowed,
                end_allowed,
                trans_allowed,
                min_tm_duration_aa=header.min_tm_duration_aa,
            )

    emissions = (emissions_sum * inv_k).astype(np.float32, copy=False)
    posteriors_l23 = (post_l23_sum * inv_k).astype(np.float32, copy=False)
    posteriors_s18 = (post_s18_sum * inv_k).astype(np.float32, copy=False)
    posteriors_c13, cs_posteriors = _numpy_collapse_marginals_state18_to_canon13(posteriors_s18)
    class_posteriors = (cls_post_sum * inv_k).astype(np.float32, copy=False)
    log_z = float(log_z_sum / float(k_members))

    # Gauge-invariant 18-state (*_CS-preserving) Posterior-Viterbi -> re-collapsed canonical 13-state path.
    viterbi_path_c13, viterbi_path_s18 = _numpy_posterior_viterbi_state18(
        posteriors_s18,
        min_tm_duration_aa=header.min_tm_duration_aa,
    )
    pred_class = _predict_primary_class_from_canon13_path(viterbi_path_c13)

    loc10_probs = ((loc10_prob_sum * inv_k) * tax_mask).astype(np.float32, copy=False)
    mem_assoc4_probs = (mem4_prob_sum * inv_k).astype(np.float32, copy=False)
    attn_mean = (attn_sum * inv_k).astype(np.float32, copy=False)
    motif_spans = compute_loc10_motif_spans_numpy(attn_mean, loc10_probs, eff_tax6)

    return EnsembleInferenceOutput(
        emissions_f32=emissions,
        viterbi_path=viterbi_path_c13,
        viterbi_path_state18=viterbi_path_s18,
        viterbi_path_latent23=viterbi_path_l23,
        log_z=log_z,
        state_posteriors_f32=posteriors_c13,
        cs_posteriors_f32=cs_posteriors,
        state_posteriors_state18_f32=posteriors_s18,
        state_posteriors_latent23_f32=posteriors_l23,
        predicted_class=pred_class,
        temperature=crf_temp,
        class_posteriors_f32=class_posteriors,
        class_confidence=float(class_posteriors[int(pred_class)]),
        loc10_probs_f32=loc10_probs,
        mem_assoc4_probs_f32=mem_assoc4_probs,
        loc10_attn_weights_f32=attn_mean,
        motif_spans=motif_spans,
    )


# ---------------------------------------------------------------------------
# Atomic PVTOPO05 Exporter (Lazy PyTorch Import)
# ---------------------------------------------------------------------------


def _atomic_write_bytes(path: Path, data: bytes | bytearray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".tmp_{os.getpid()}_{path.name}"
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _extract_packed_v5_member_tensors(
    model: Any,
) -> tuple[dict[str, npt.NDArray[np.float32]], dict[str, Any]]:
    """Extracts and BLIS/tap-first packs all inference tensors of a PVTOPO05 TopoCrfModel.

    Training-only aux_cleavage_head and lupi_heads are strictly stripped (0 bytes exported).
    """
    from .constants import ArchKind
    from .models import DilatedConvBackbone, DilatedDepthwiseBlock

    if model.arch not in (
        ArchKind.A1_V2,
        ArchKind.A1_V2_LOC10,
        ArchKind.A1_V2_BIGRU_LOC10,
    ) or not isinstance(model.backbone, DilatedConvBackbone):
        raise ValueError(
            f"PVTOPO05 export supports A1-V2-Loc10 / A1-V2-BiGRU-Loc10 DilatedConvBackbone, got {model.arch!r}"
        )

    bb = model.backbone
    if not bb.use_multiscale_stem or bb.stem_k3 is None or bb.stem_k9 is None or bb.stem_conv is not None:
        raise ValueError("PVTOPO05 export requires multi-scale parallel stem (stem_k3 + stem_k9)")
    if model.loc_head is None:
        raise ValueError("PVTOPO05 export requires decoupled Loc10MemAssocHead (use_loc10_head=True)")
    if model.crf.tax_crf_bias is None:
        raise ValueError("PVTOPO05 export requires O(1) 6x23 tax_crf_bias (use_tax_crf_bias=True)")

    blocks_typed: list[DilatedDepthwiseBlock] = []
    for raw_blk in bb.blocks:
        if not isinstance(raw_blk, DilatedDepthwiseBlock):
            raise ValueError(f"Unexpected block type: {type(raw_blk).__name__}")
        blocks_typed.append(raw_blk)
    if any(blk.se is not None for blk in blocks_typed):
        raise ValueError("PVTOPO05 forbids legacy SE gates")

    input_dim = int(bb.stem_k3.in_channels)
    if int(bb.stem_k9.in_channels) != input_dim or input_dim != FEATURE_DIM_V5:
        raise ValueError(
            f"PVTOPO05 requires input_dim={FEATURE_DIM_V5}, got "
            f"stem_k3.in={bb.stem_k3.in_channels}, stem_k9.in={bb.stem_k9.in_channels}"
        )
    half_k3 = int(bb.stem_k3.out_channels)
    half_k9 = int(bb.stem_k9.out_channels)
    if half_k3 != half_k9:
        raise ValueError(
            f"PVTOPO05 requires symmetric multi-scale stem channels, got {half_k3} vs {half_k9}"
        )
    channels = half_k3 + half_k9
    if channels < 32 or channels > PVTOPO_MAX_CHANNELS or (channels % 32) != 0:
        raise ValueError(
            f"PVTOPO05 requires channels in 32..={PVTOPO_MAX_CHANNELS} multiple of 32, got {channels}"
        )
    stem_k1 = int(bb.stem_k3.kernel_size[0])
    stem_k2 = int(bb.stem_k9.kernel_size[0])
    bigru_hidden = int(bb.bigru_hidden)
    arch_id = PvtopoArchId.A1_V2_BIGRU_LOC10 if bigru_hidden > 0 else PvtopoArchId.A1_V2_LOC10

    num_blocks = len(blocks_typed)
    if num_blocks < 1 or num_blocks > PVTOPO_MAX_BLOCKS:
        raise ValueError(f"Invalid num_blocks {num_blocks}")
    kernel_size = int(blocks_typed[0].dwconv.kernel_size[0])
    expand_channels = int(blocks_typed[0].pw1.out_features)
    if expand_channels % channels != 0:
        raise ValueError("pw1 out_features must be an integer multiple of channels")
    expand_ratio = expand_channels // channels
    dilations = tuple(int(blk.dwconv.dilation[0]) for blk in blocks_typed)
    ln_eps = float(bb.stem_ln.eps)

    global_ctx_block_mask = 0
    global_ctx_bottleneck: int | None = None
    for b_idx, blk in enumerate(blocks_typed):
        if int(blk.dwconv.kernel_size[0]) != kernel_size:
            raise ValueError("All blocks must share identical kernel_size")
        if int(blk.pw1.out_features) != expand_channels:
            raise ValueError("All blocks must share identical expand_ratio")
        if float(blk.ln.eps) != ln_eps:
            raise ValueError("All LayerNorm modules must share identical eps")
        if blk.global_ctx is not None:
            global_ctx_block_mask |= 1 << b_idx
            bn = int(blk.global_ctx.bottleneck)
            if global_ctx_bottleneck is None:
                global_ctx_bottleneck = bn
            elif bn != global_ctx_bottleneck:
                raise ValueError(f"Block {b_idx} global_ctx.bottleneck={bn} != {global_ctx_bottleneck}")
            if float(blk.global_ctx.ln.eps) != ln_eps:
                raise ValueError(f"Block {b_idx} global_ctx.ln.eps != stem_ln.eps")
    if float(bb.out_ln.eps) != ln_eps:
        raise ValueError("out_ln.eps must match stem_ln.eps")
    if float(model.loc_head.loc_ln.eps) != ln_eps or float(model.loc_head.mem_ln.eps) != ln_eps:
        raise ValueError("loc_head LayerNorm eps must match stem_ln.eps")

    grammar = model.crf.grammar
    if grammar.num_states != NUM_LATENT_CRF_STATES:
        raise ValueError(
            f"PVTOPO05 requires 23-state Latent-CS CRF grammar, got {grammar.num_states} states"
        )

    sd: dict[str, npt.NDArray[np.float32]] = {
        k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()
    }

    start_s = np.ascontiguousarray(sd["crf.start_scores"], dtype="<f4").copy()
    end_s = np.ascontiguousarray(sd["crf.end_scores"], dtype="<f4").copy()
    trans_s = np.ascontiguousarray(sd["crf.transitions"], dtype="<f4").copy()
    tax_bias = np.ascontiguousarray(sd["crf.tax_crf_bias"], dtype="<f4").copy()
    start_allowed = np.array(
        [bool((grammar.legal_start_mask >> i) & 1) for i in range(grammar.num_states)]
    )
    end_allowed = np.array(
        [bool((grammar.legal_end_mask >> i) & 1) for i in range(grammar.num_states)]
    )
    trans_allowed = np.array(
        [
            [bool((grammar.next_state_masks[u] >> v) & 1) for v in range(grammar.num_states)]
            for u in range(grammar.num_states)
        ]
    )
    start_s[~start_allowed] = np.float32(0.0)
    end_s[~end_allowed] = np.float32(0.0)
    trans_s[~trans_allowed] = np.float32(0.0)
    tax_bias[:, ~start_allowed] = np.float32(0.0)

    packed: dict[str, npt.NDArray[np.float32]] = {
        "stem_k3.weight": pack_stem_conv_blis(sd["backbone.stem_k3.weight"]),
        "stem_k3.bias": np.ascontiguousarray(sd["backbone.stem_k3.bias"], dtype="<f4"),
        "stem_k9.weight": pack_stem_conv_blis(sd["backbone.stem_k9.weight"]),
        "stem_k9.bias": np.ascontiguousarray(sd["backbone.stem_k9.bias"], dtype="<f4"),
        "stem_ln.weight": np.ascontiguousarray(sd["backbone.stem_ln.weight"], dtype="<f4"),
        "stem_ln.bias": np.ascontiguousarray(sd["backbone.stem_ln.bias"], dtype="<f4"),
    }
    for b in range(num_blocks):
        packed[f"blocks.{b}.dwconv.weight"] = pack_dwconv_tap_first(
            sd[f"backbone.blocks.{b}.dwconv.weight"]
        )
        packed[f"blocks.{b}.dwconv.bias"] = np.ascontiguousarray(
            sd[f"backbone.blocks.{b}.dwconv.bias"], dtype="<f4"
        )
        packed[f"blocks.{b}.ln.weight"] = np.ascontiguousarray(
            sd[f"backbone.blocks.{b}.ln.weight"], dtype="<f4"
        )
        packed[f"blocks.{b}.ln.bias"] = np.ascontiguousarray(
            sd[f"backbone.blocks.{b}.ln.bias"], dtype="<f4"
        )
        packed[f"blocks.{b}.pw1.weight"] = pack_linear_blis(sd[f"backbone.blocks.{b}.pw1.weight"])
        packed[f"blocks.{b}.pw1.bias"] = np.ascontiguousarray(
            sd[f"backbone.blocks.{b}.pw1.bias"], dtype="<f4"
        )
        packed[f"blocks.{b}.pw2.weight"] = pack_linear_blis(sd[f"backbone.blocks.{b}.pw2.weight"])
        packed[f"blocks.{b}.pw2.bias"] = np.ascontiguousarray(
            sd[f"backbone.blocks.{b}.pw2.bias"], dtype="<f4"
        )
        if (global_ctx_block_mask >> b) & 1:
            packed[f"blocks.{b}.global_ctx.fc1.weight"] = np.ascontiguousarray(
                sd[f"backbone.blocks.{b}.global_ctx.fc1.weight"], dtype="<f4"
            )
            packed[f"blocks.{b}.global_ctx.fc1.bias"] = np.ascontiguousarray(
                sd[f"backbone.blocks.{b}.global_ctx.fc1.bias"], dtype="<f4"
            )
            packed[f"blocks.{b}.global_ctx.ln.weight"] = np.ascontiguousarray(
                sd[f"backbone.blocks.{b}.global_ctx.ln.weight"], dtype="<f4"
            )
            packed[f"blocks.{b}.global_ctx.ln.bias"] = np.ascontiguousarray(
                sd[f"backbone.blocks.{b}.global_ctx.ln.bias"], dtype="<f4"
            )
            packed[f"blocks.{b}.global_ctx.fc2.weight"] = np.ascontiguousarray(
                sd[f"backbone.blocks.{b}.global_ctx.fc2.weight"], dtype="<f4"
            )
            packed[f"blocks.{b}.global_ctx.fc2.bias"] = np.ascontiguousarray(
                sd[f"backbone.blocks.{b}.global_ctx.fc2.bias"], dtype="<f4"
            )
    if bigru_hidden > 0:
        for g_name in (
            "weight_ih_l0",
            "weight_hh_l0",
            "bias_ih_l0",
            "bias_hh_l0",
            "weight_ih_l0_reverse",
            "weight_hh_l0_reverse",
            "bias_ih_l0_reverse",
            "bias_hh_l0_reverse",
        ):
            packed[f"gru.{g_name}"] = np.ascontiguousarray(sd[f"backbone.gru.{g_name}"], dtype="<f4")

    packed["out_ln.weight"] = np.ascontiguousarray(sd["backbone.out_ln.weight"], dtype="<f4")
    packed["out_ln.bias"] = np.ascontiguousarray(sd["backbone.out_ln.bias"], dtype="<f4")
    packed["head.weight"] = np.ascontiguousarray(sd["backbone.head.weight"], dtype="<f4")
    packed["head.bias"] = np.ascontiguousarray(sd["backbone.head.bias"], dtype="<f4")
    packed["crf.start_scores"] = start_s
    packed["crf.end_scores"] = end_s
    packed["crf.transitions"] = trans_s
    packed["crf.tax_crf_bias"] = tax_bias

    for loc_key in (
        "attn_proj.weight",
        "attn_proj.bias",
        "loc_fc1.weight",
        "loc_fc1.bias",
        "loc_ln.weight",
        "loc_ln.bias",
        "loc_out_weight",
        "loc_out_bias",
        "mem_fc1.weight",
        "mem_fc1.bias",
        "mem_ln.weight",
        "mem_ln.bias",
        "mem_fc2.weight",
        "mem_fc2.bias",
    ):
        packed[f"loc_head.{loc_key}"] = np.ascontiguousarray(sd[f"loc_head.{loc_key}"], dtype="<f4")

    for name, arr in packed.items():
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite weight detected in tensor '{name}' prior to PVTOPO05 export")

    meta = {
        "arch_id": arch_id,
        "input_dim": input_dim,
        "channels": channels,
        "bigru_hidden": bigru_hidden,
        "stem_k1": stem_k1,
        "stem_k2": stem_k2,
        "kernel_size": kernel_size,
        "num_blocks": num_blocks,
        "expand_ratio": expand_ratio,
        "dilations": dilations + (0,) * (PVTOPO_MAX_BLOCKS - num_blocks),
        "layer_norm_eps": ln_eps,
        "grammar": grammar,
        "min_tm_duration_aa": int(
            getattr(model, "min_tm_duration_aa", PVTOPO_DEFAULT_MIN_TM_DURATION_AA)
        ),
        "global_ctx_block_mask": global_ctx_block_mask,
        "global_ctx_bottleneck": 0 if global_ctx_bottleneck is None else global_ctx_bottleneck,
        "loc_head_bottleneck": int(model.loc_head.bottleneck),
        "use_loc_global_ctx": bool(model.loc_head.use_global_ctx),
    }
    return packed, meta


def _normalize_2d_temps(
    raw: Sequence[Sequence[float]] | None,
    default: tuple[tuple[float, ...], ...],
    cols: int,
    name: str,
) -> tuple[tuple[float, ...], ...]:
    if raw is None:
        return default
    if len(raw) != 4:
        raise ValueError(f"{name} must have 4 regimes, got {len(raw)}")
    out: list[tuple[float, ...]] = []
    for r_i, row in enumerate(raw):
        if len(row) != cols:
            raise ValueError(f"{name}[{r_i}] length {len(row)} != {cols}")
        vals = tuple(float(v) for v in row)
        for c_i, t_val in enumerate(vals):
            _validate_temp(f"{name}[{r_i}][{c_i}]", t_val)
        out.append(vals)
    return tuple(out)


def export_pvtopo_from_models(
    models: list[Any],
    out_path: Path,
    *,
    temperatures_f32: tuple[float, float, float, float] = _DEFAULT_CRF_TEMPS,
    loc10_temperatures_f32: Sequence[Sequence[float]] | None = None,
    memassoc4_temperatures_f32: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Serializes 1..=5 PVTOPO05 models into an atomic, 64B-aligned 512 B-header .pvtopo file."""
    if not models or len(models) > PVTOPO_MAX_MEMBERS:
        raise ValueError(
            f"PVTOPO05 requires 1..={PVTOPO_MAX_MEMBERS} ensemble members, got {len(models)}"
        )
    temps = tuple(float(t) for t in temperatures_f32)
    if len(temps) != 4:
        raise ValueError(f"Expected 4 CRF regime temperatures, got {len(temps)}")
    for idx, t_val in enumerate(temps):
        _validate_temp(f"crf_temperatures_f32[{idx}]", t_val)

    loc10_temps = _normalize_2d_temps(
        loc10_temperatures_f32, _DEFAULT_LOC10_TEMPS, PVTOPO_NUM_LOC_CLASSES, "loc10_temperatures_f32"
    )
    mem4_temps = _normalize_2d_temps(
        memassoc4_temperatures_f32,
        _DEFAULT_MEMASSOC4_TEMPS,
        PVTOPO_NUM_MEM_ASSOC,
        "memassoc4_temperatures_f32",
    )

    member_packs: list[dict[str, npt.NDArray[np.float32]]] = []
    ref_meta: dict[str, Any] | None = None
    for idx, model in enumerate(models):
        packed, meta = _extract_packed_v5_member_tensors(model)
        if ref_meta is None:
            ref_meta = meta
        elif meta != ref_meta:
            raise ValueError(
                f"Ensemble member {idx} architecture/grammar metadata mismatches member 0"
            )
        member_packs.append(packed)

    assert ref_meta is not None
    grammar = ref_meta["grammar"]
    specs = _tensor_specs_for_v5(
        input_dim=ref_meta["input_dim"],
        channels=ref_meta["channels"],
        stem_k1=ref_meta["stem_k1"],
        stem_k2=ref_meta["stem_k2"],
        kernel_size=ref_meta["kernel_size"],
        num_blocks=ref_meta["num_blocks"],
        expand_ratio=ref_meta["expand_ratio"],
        num_states=grammar.num_states,
        num_loc_classes=PVTOPO_NUM_LOC_CLASSES,
        num_mem_assoc=PVTOPO_NUM_MEM_ASSOC,
        global_ctx_block_mask=ref_meta["global_ctx_block_mask"],
        global_ctx_bottleneck=ref_meta["global_ctx_bottleneck"],
        bigru_hidden=ref_meta["bigru_hidden"],
        loc_head_bottleneck=ref_meta["loc_head_bottleneck"],
        use_loc_global_ctx=bool(ref_meta["use_loc_global_ctx"]),
    )
    stride = compute_member_stride_bytes(
        input_dim=ref_meta["input_dim"],
        channels=ref_meta["channels"],
        stem_k1=ref_meta["stem_k1"],
        stem_k2=ref_meta["stem_k2"],
        kernel_size=ref_meta["kernel_size"],
        num_blocks=ref_meta["num_blocks"],
        expand_ratio=ref_meta["expand_ratio"],
        num_states=grammar.num_states,
        num_loc_classes=PVTOPO_NUM_LOC_CLASSES,
        num_mem_assoc=PVTOPO_NUM_MEM_ASSOC,
        global_ctx_block_mask=ref_meta["global_ctx_block_mask"],
        global_ctx_bottleneck=ref_meta["global_ctx_bottleneck"],
        bigru_hidden=ref_meta["bigru_hidden"],
        loc_head_bottleneck=ref_meta["loc_head_bottleneck"],
        use_loc_global_ctx=bool(ref_meta["use_loc_global_ctx"]),
    )
    num_members = len(member_packs)
    payload_bytes = num_members * stride
    payload_buf = bytearray(payload_bytes)

    for m_idx, packed in enumerate(member_packs):
        cursor = m_idx * stride
        for name, expected_shape in specs:
            arr = packed[name]
            if arr.shape != expected_shape:
                raise ValueError(f"Tensor '{name}' shape {arr.shape} != expected {expected_shape}")
            raw = arr.tobytes(order="C")
            payload_buf[cursor : cursor + len(raw)] = raw
            cursor += align64(len(raw))
        assert cursor == (m_idx + 1) * stride

    payload_crc = crc32c(payload_buf)
    payload_sha = hashlib.sha256(payload_buf).digest()
    header = PvtopoHeader(
        version=PVTOPO_VERSION_V5,
        arch_id=ref_meta["arch_id"],
        payload_offset=PVTOPO_HEADER_BYTES,
        payload_bytes=payload_bytes,
        member_stride_bytes=stride,
        payload_crc32c=payload_crc,
        header_crc32c=0,
        payload_sha256=payload_sha,
        crf_temperatures_f32=(temps[0], temps[1], temps[2], temps[3]),
        loc10_temperatures_f32=loc10_temps,
        memassoc4_temperatures_f32=mem4_temps,
        legal_start_mask=grammar.legal_start_mask,
        legal_end_mask=grammar.legal_end_mask,
        next_state_masks=grammar.next_state_masks,
        layer_norm_eps=ref_meta["layer_norm_eps"],
        flags=(
            PVTOPO_V5_CANONICAL_FLAGS | PVTOPO_FLAG_LOC10_GLOBAL_CTX
            if ref_meta["use_loc_global_ctx"]
            else PVTOPO_V5_CANONICAL_FLAGS
        ),
        dilations=ref_meta["dilations"],
        input_dim=ref_meta["input_dim"],
        channels=ref_meta["channels"],
        bigru_hidden=int(ref_meta["bigru_hidden"]),
        num_members=num_members,
        num_states=grammar.num_states,
        num_loc_classes=PVTOPO_NUM_LOC_CLASSES,
        num_mem_assoc=PVTOPO_NUM_MEM_ASSOC,
        stem_k1=ref_meta["stem_k1"],
        stem_k2=ref_meta["stem_k2"],
        kernel_size=ref_meta["kernel_size"],
        num_blocks=ref_meta["num_blocks"],
        expand_ratio=ref_meta["expand_ratio"],
        min_tm_duration_aa=int(ref_meta["min_tm_duration_aa"]),
        global_ctx_block_mask=int(ref_meta["global_ctx_block_mask"]),
        global_ctx_bottleneck=int(ref_meta["global_ctx_bottleneck"]),
        loc_head_bottleneck=int(ref_meta["loc_head_bottleneck"]),
        weight_dtype=PVTOPO_WEIGHT_DTYPE_F32,
    )
    header_bytes = header.pack()
    full_bytes = bytearray(PVTOPO_HEADER_BYTES + payload_bytes)
    full_bytes[:PVTOPO_HEADER_BYTES] = header_bytes
    full_bytes[PVTOPO_HEADER_BYTES:] = payload_buf

    out_path = Path(out_path)
    _atomic_write_bytes(out_path, full_bytes)

    with MmapPvtopoModel(out_path) as verified:
        meta_out = verified.header.to_metadata_dict()
        meta_out["path"] = str(out_path)
        meta_out["file_bytes"] = len(full_bytes)
        meta_out["file_sha256_hex"] = hashlib.sha256(full_bytes).hexdigest()
        return meta_out


def export_pvtopo_from_checkpoints(
    checkpoint_paths: list[Path],
    out_path: Path,
    *,
    temperatures_f32: tuple[float, float, float, float] = _DEFAULT_CRF_TEMPS,
    loc10_temperatures_f32: Sequence[Sequence[float]] | None = None,
    memassoc4_temperatures_f32: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Loads 1..=5 checkpoints on CPU, validates PVTOPO05 feature semantics, and exports a validated binary."""
    from .evaluate import infer_feature_config_from_checkpoint, load_checkpoint

    models: list[Any] = []
    for p in checkpoint_paths:
        model, raw = load_checkpoint(Path(p))
        fc = infer_feature_config_from_checkpoint(raw)
        if fc != V5_FEATURE_CONFIG:
            raise ValueError(
                f"Checkpoint {p} feature_config {fc} != required PVTOPO05 {V5_FEATURE_CONFIG}"
            )
        models.append(model)
    return export_pvtopo_from_models(
        models,
        out_path,
        temperatures_f32=temperatures_f32,
        loc10_temperatures_f32=loc10_temperatures_f32,
        memassoc4_temperatures_f32=memassoc4_temperatures_f32,
    )


# ---------------------------------------------------------------------------
# PyTorch Reference Ensemble Inference & 8-Case Golden Parity Fixture
# ---------------------------------------------------------------------------


def pytorch_infer_ensemble(
    models: list[Any],
    features: npt.NDArray[Any],
    *,
    temperature: float,
    loc10_temperatures: Sequence[float] | None = None,
    memassoc4_temperatures: Sequence[float] | None = None,
    lineage_tax6: int | None = None,
) -> EnsembleInferenceOutput:
    """Exact fp32 PyTorch ensemble inference reference for PVTOPO05."""
    import torch

    from .crf import (
        collapse_marginals_to_state18,
        collapse_state18_marginals_to_canon13,
        crf_class_posteriors_from_potentials,
        crf_marginals_from_potentials,
        crf_viterbi_from_potentials,
    )
    from .models import compute_loc10_motif_spans

    if not models:
        raise ValueError("models list must be non-empty")
    feats_np = np.ascontiguousarray(features, dtype=np.float32)
    eff_tax6 = (
        int(np.argmax(feats_np[0, SLICE_TAX6_V5]))
        if lineage_tax6 is None
        else int(lineage_tax6)
    )
    feats_t = torch.from_numpy(feats_np).unsqueeze(0)
    lengths_t = torch.tensor([feats_np.shape[0]], dtype=torch.int64)
    tax_t = torch.tensor([eff_tax6], dtype=torch.int64)
    grammar = models[0].crf.grammar
    min_tm_duration_aa = int(getattr(models[0], "min_tm_duration_aa", 1))
    for idx, model in enumerate(models[1:], start=1):
        if int(getattr(model, "min_tm_duration_aa", 1)) != min_tm_duration_aa:
            raise ValueError(
                f"Ensemble member {idx} min_tm_duration_aa disagrees with member 0 ({min_tm_duration_aa})"
            )

    loc_t_vec = torch.tensor(
        [1.0] * PVTOPO_NUM_LOC_CLASSES
        if loc10_temperatures is None
        else [float(v) for v in loc10_temperatures],
        dtype=torch.float32,
    )
    mem_t_vec = torch.tensor(
        [1.0] * PVTOPO_NUM_MEM_ASSOC
        if memassoc4_temperatures is None
        else [float(v) for v in memassoc4_temperatures],
        dtype=torch.float32,
    )
    tax_mask_t = torch.tensor(LOC10_TAX_MASK[eff_tax6], dtype=torch.float32)

    k_members = len(models)
    with torch.no_grad():
        emit_sum = torch.zeros((1, feats_np.shape[0], grammar.num_states), dtype=torch.float32)
        post_raw_sum = torch.zeros((1, feats_np.shape[0], grammar.num_states), dtype=torch.float32)
        post_s18_sum = torch.zeros((1, feats_np.shape[0], NUM_STATE18_STATES), dtype=torch.float32)
        cls_post_sum = torch.zeros((1, 8), dtype=torch.float32)
        loc10_prob_sum = torch.zeros((PVTOPO_NUM_LOC_CLASSES,), dtype=torch.float32)
        mem4_prob_sum = torch.zeros((PVTOPO_NUM_MEM_ASSOC,), dtype=torch.float32)
        attn_sum = torch.zeros((feats_np.shape[0], PVTOPO_NUM_LOC_CLASSES), dtype=torch.float32)
        log_z_sum = 0.0
        viterbi_path_l23: list[int] = []

        for model in models:
            model.eval()
            m_emit, _, _, loc_out = model.forward_trunk_and_heads(
                feats_t, lengths_t, tax_t, compute_aux=False
            )
            m_emit = m_emit.to(torch.float32)
            assert loc_out is not None
            m_start = model.crf.start_scores.detach().to(torch.float32)
            m_end = model.crf.end_scores.detach().to(torch.float32)
            m_trans = model.crf.transitions.detach().to(torch.float32)
            m_bias = model.crf.resolve_start_bias(1, feats_t.device, tax_t)
            emit_sum += m_emit

            m_post_raw, m_log_z = crf_marginals_from_potentials(
                m_emit,
                m_start,
                m_end,
                m_trans,
                lengths_t,
                grammar,
                temperature=temperature,
                min_tm_duration_aa=min_tm_duration_aa,
                start_bias=m_bias,
            )
            post_raw_sum += m_post_raw
            post_s18_sum += collapse_marginals_to_state18(m_post_raw, grammar)
            log_z_sum += float(m_log_z[0].item())

            m_cls_post = crf_class_posteriors_from_potentials(
                m_emit,
                m_start,
                m_end,
                m_trans,
                lengths_t,
                grammar,
                temperature=temperature,
                min_tm_duration_aa=min_tm_duration_aa,
                start_bias=m_bias,
            )
            cls_post_sum += m_cls_post

            loc10_prob_sum += torch.sigmoid(loc_out.loc10_logits[0] / loc_t_vec)
            mem4_prob_sum += torch.sigmoid(loc_out.mem_assoc4_logits[0] / mem_t_vec)
            attn_sum += loc_out.attn_weights[0]

            if k_members == 1:
                viterbi_path_l23 = crf_viterbi_from_potentials(
                    m_emit,
                    m_start,
                    m_end,
                    m_trans,
                    lengths_t,
                    grammar,
                    min_tm_duration_aa=min_tm_duration_aa,
                    start_bias=m_bias,
                )[0]

        inv_k = 1.0 / float(k_members)
        emit_bar = emit_sum * inv_k
        post_raw_bar = post_raw_sum * inv_k
        post_s18_bar = post_s18_sum * inv_k
        post_c13_bar, cs5_bar = collapse_state18_marginals_to_canon13(post_s18_bar)
        cls_post_bar = cls_post_sum * inv_k
        loc10_probs_np = ((loc10_prob_sum * inv_k) * tax_mask_t).cpu().numpy().astype(np.float32)
        mem4_probs_np = (mem4_prob_sum * inv_k).cpu().numpy().astype(np.float32)
        attn_mean_np = (attn_sum * inv_k).cpu().numpy().astype(np.float32)

    post_s18_np = post_s18_bar[0].cpu().numpy().astype(np.float32, copy=True)
    post_c13_np = post_c13_bar[0].cpu().numpy().astype(np.float32, copy=True)
    cs5_np = cs5_bar[0].cpu().numpy().astype(np.float32, copy=True)
    viterbi_path_c13, viterbi_path_s18 = _numpy_posterior_viterbi_state18(
        post_s18_np,
        min_tm_duration_aa=min_tm_duration_aa,
    )
    pred_class = _predict_primary_class_from_canon13_path(viterbi_path_c13)
    cls_post_np = cls_post_bar[0].cpu().numpy().astype(np.float32, copy=True)
    motif_spans = compute_loc10_motif_spans(attn_mean_np, loc10_probs_np, eff_tax6)
    return EnsembleInferenceOutput(
        emissions_f32=emit_bar[0].cpu().numpy().astype(np.float32, copy=True),
        viterbi_path=viterbi_path_c13,
        viterbi_path_state18=viterbi_path_s18,
        viterbi_path_latent23=viterbi_path_l23,
        log_z=float(log_z_sum * inv_k),
        state_posteriors_f32=post_c13_np,
        cs_posteriors_f32=cs5_np,
        state_posteriors_state18_f32=post_s18_np,
        state_posteriors_latent23_f32=post_raw_bar[0].cpu().numpy().astype(np.float32, copy=True),
        predicted_class=pred_class,
        temperature=float(temperature),
        class_posteriors_f32=cls_post_np,
        class_confidence=float(cls_post_np[int(pred_class)]),
        loc10_probs_f32=loc10_probs_np,
        mem_assoc4_probs_f32=mem4_probs_np,
        loc10_attn_weights_f32=attn_mean_np,
        motif_spans=motif_spans,
    )


def _encode_ref_output(out: EnsembleInferenceOutput) -> dict[str, Any]:
    return {
        "temperature": out.temperature,
        "emissions": out.emissions_f32.tolist(),
        "viterbi_path": out.viterbi_path,
        "viterbi_path_state18": out.viterbi_path_state18,
        "viterbi_path_latent23": out.viterbi_path_latent23,
        "log_z": out.log_z,
        "state_posteriors": out.state_posteriors_f32.tolist(),
        "cs_posteriors": out.cs_posteriors_f32.tolist(),
        "state_posteriors_state18": out.state_posteriors_state18_f32.tolist(),
        "state_posteriors_latent23": out.state_posteriors_latent23_f32.tolist(),
        "predicted_class": int(out.predicted_class),
        "predicted_class_name": out.predicted_class.display_name,
        "class_posteriors": out.class_posteriors_f32.tolist(),
        "class_confidence": out.class_confidence,
        "loc10_probs": out.loc10_probs_f32.tolist(),
        "mem_assoc4_probs": out.mem_assoc4_probs_f32.tolist(),
        "loc10_attn_weights": out.loc10_attn_weights_f32.tolist(),
        "motif_spans": [list(sp) if sp is not None else None for sp in out.motif_spans],
    }


def _make_synthetic_case_inputs(
    *,
    case_id: str,
    seq_len: int,
    lineage_tax6: int,
    regime: ModalityRegime,
    seed: int,
    n_eff: float = 16.0,
    adversarial_mask_nterm_3d_aa: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    aa_u8 = rng.integers(0, NUM_AA_TOKENS, size=seq_len, dtype=np.uint8)
    if seq_len >= 5:
        aa_u8[0] = 10
        aa_u8[-1] = UNKNOWN_AA_U8

    raw_msa = rng.random((seq_len, MSA_PROFILE_CHANNELS), dtype=np.float32)
    raw_msa[:, :20] /= np.maximum(raw_msa[:, :20].sum(axis=1, keepdims=True), np.float32(1e-6))
    raw_msa[:, 20] = rng.uniform(0.0, 0.5, size=seq_len).astype(np.float32)
    raw_msa[:, 21] = rng.uniform(0.1, 0.9, size=seq_len).astype(np.float32)
    has_msa = np.ones((seq_len,), dtype=np.uint8)
    if seq_len >= 8:
        has_msa[2:4] = 0
    if not regime.use_msa:
        has_msa[:] = 0
    msa_profile = raw_msa * has_msa[:, None].astype(np.float32)

    raw_3d = np.zeros((seq_len, STRUCT_3D_CHANNELS_V4), dtype=np.float32)
    ss_idx = rng.integers(0, 3, size=seq_len)
    raw_3d[np.arange(seq_len), ss_idx] = 1.0
    raw_3d[:, 3] = rng.uniform(0.0, 1.0, size=seq_len).astype(np.float32)
    raw_3d[:, 4] = rng.uniform(0.4, 0.99, size=seq_len).astype(np.float32)
    has_3d = np.ones((seq_len,), dtype=np.uint8)
    if not regime.use_3d:
        has_3d[:] = 0
    elif adversarial_mask_nterm_3d_aa > 0:
        has_3d[: min(adversarial_mask_nterm_3d_aa, seq_len)] = 0
    raw_3d *= has_3d[:, None].astype(np.float32)
    raw_3d[:, 5] = has_3d.astype(np.float32)

    return {
        "case_id": case_id,
        "source_kind": "synthetic",
        "regime": regime.value,
        "regime_index": list(ModalityRegime).index(regime),
        "seq_len": seq_len,
        "lineage_tax6": int(lineage_tax6),
        "n_eff": float(n_eff),
        "aa_u8": aa_u8,
        "msa_profile_f32": msa_profile,
        "has_msa_col": has_msa,
        "struct_3d_f32": raw_3d,
        "has_3d_col": has_3d,
        "adversarial_mask_nterm_3d_aa": int(adversarial_mask_nterm_3d_aa),
    }


def _select_fold0_case_inputs(
    shards_dir: Path,
    *,
    verify_sha256: bool = True,
) -> list[dict[str, Any]]:
    from .constants import PresenceFlags
    from .dataset import TopoShardCorpus

    with TopoShardCorpus(
        shards_dir, verify_sha256=verify_sha256, verify_section_crc32c=False
    ) as corpus:
        _, val_refs = corpus.split_train_val(val_fold=0, recompute_transitive_folds=None)
        compact_refs = sorted(
            [r for r in val_refs if r.has_topology_crf and 40 <= r.seq_len <= 180],
            key=lambda r: (r.seq_len, r.shard_idx, r.rec_idx),
        )
        has_both = [
            r
            for r in compact_refs
            if (r.presence_flags & int(PresenceFlags.HAS_MSA_PROFILE)) != 0
            and (r.presence_flags & int(PresenceFlags.HAS_3D_FEATURES)) != 0
        ]
        used: set[tuple[int, int]] = set()

        def pick(target_class: TopoProteinClass) -> Any:
            for r in has_both:
                key = (r.shard_idx, r.rec_idx)
                if key not in used and r.primary_class == int(target_class):
                    used.add(key)
                    return r
            for r in compact_refs:
                key = (r.shard_idx, r.rec_idx)
                if key not in used:
                    used.add(key)
                    return r
            raise ValueError("Insufficient Fold-0 chains for golden parity selection")

        specs = [
            ("fold0_sec_spi_1d", pick(TopoProteinClass.SEC_SPI), ModalityRegime.SEQ_1D_ONLY, 0),
            ("fold0_alpha_tm_1d_msa", pick(TopoProteinClass.ALPHA_TM), ModalityRegime.SEQ_1D_MSA, 0),
            (
                "fold0_globular_1d_3d_nterm30_mask",
                pick(TopoProteinClass.GLOBULAR),
                ModalityRegime.SEQ_1D_3D,
                30,
            ),
            ("fold0_beta_or_mtp_1d_msa_3d", pick(TopoProteinClass.MTP), ModalityRegime.SEQ_1D_MSA_3D, 0),
        ]

        out: list[dict[str, Any]] = []
        for case_id, ref, regime, nterm_mask in specs:
            aa_u8, _lmask, col_flags, msa_f32, s3d_f32 = corpus.slice_protein_views(ref)
            has_msa = ((col_flags & int(ColFlags.HAS_MSA_COL)) != 0).astype(np.uint8)
            has_3d = ((col_flags & int(ColFlags.HAS_3D_COL)) != 0).astype(np.uint8)
            if not regime.use_msa:
                has_msa[:] = 0
            if not regime.use_3d:
                has_3d[:] = 0
            elif nterm_mask > 0:
                has_3d[: min(nterm_mask, ref.seq_len)] = 0
            msa_clean = np.ascontiguousarray(msa_f32, dtype=np.float32) * has_msa[:, None].astype(
                np.float32
            )
            s3d_v4 = s3d_f32[:, :STRUCT_3D_CHANNELS_V4]
            s3d_clean = np.ascontiguousarray(s3d_v4, dtype=np.float32) * has_3d[:, None].astype(
                np.float32
            )
            s3d_clean[:, 5] = has_3d.astype(np.float32)
            out.append(
                {
                    "case_id": case_id,
                    "source_kind": "fold0_val",
                    "regime": regime.value,
                    "regime_index": list(ModalityRegime).index(regime),
                    "seq_len": int(ref.seq_len),
                    "lineage_tax6": int(ref.lineage_tax6),
                    "n_eff": float(ref.n_eff),
                    "aa_u8": np.ascontiguousarray(aa_u8, dtype=np.uint8),
                    "msa_profile_f32": msa_clean,
                    "has_msa_col": has_msa,
                    "struct_3d_f32": s3d_clean,
                    "has_3d_col": has_3d,
                    "adversarial_mask_nterm_3d_aa": int(nterm_mask),
                }
            )
        return out


def generate_golden_parity_fixture(
    fold_checkpoints: list[Path],
    fold0_pvtopo_path: Path,
    ensemble_pvtopo_path: Path,
    out_json_path: Path,
    *,
    shards_dir: Path | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Generates 8 deterministic PVTOPO05 golden parity cases (PyTorch refs) and verifies pure-NumPy parity."""
    from .evaluate import load_checkpoint

    models = [load_checkpoint(Path(p))[0] for p in fold_checkpoints]
    with MmapPvtopoModel(fold0_pvtopo_path) as m0, MmapPvtopoModel(ensemble_pvtopo_path) as m5:
        hdr0 = m0.header
        hdr5 = m5.header

    raw_cases: list[dict[str, Any]] = [
        _make_synthetic_case_inputs(
            case_id="syn_1d_only_L17",
            seq_len=17,
            lineage_tax6=int(LineageTax6.EUK_NON_PLASTID),
            regime=ModalityRegime.SEQ_1D_ONLY,
            seed=101,
            n_eff=0.0,
        ),
        _make_synthetic_case_inputs(
            case_id="syn_1d_msa_L48",
            seq_len=48,
            lineage_tax6=int(LineageTax6.BAC_GRAM_NEG),
            regime=ModalityRegime.SEQ_1D_MSA,
            seed=102,
            n_eff=7.5,
        ),
        _make_synthetic_case_inputs(
            case_id="syn_1d_3d_nterm20_mask_L64",
            seq_len=64,
            lineage_tax6=int(LineageTax6.ARC),
            regime=ModalityRegime.SEQ_1D_3D,
            seed=103,
            n_eff=0.0,
            adversarial_mask_nterm_3d_aa=20,
        ),
        _make_synthetic_case_inputs(
            case_id="syn_1d_msa_3d_L96",
            seq_len=96,
            lineage_tax6=int(LineageTax6.EUK_PLASTID),
            regime=ModalityRegime.SEQ_1D_MSA_3D,
            seed=104,
            n_eff=128.0,
        ),
    ]
    if shards_dir is not None:
        raw_cases.extend(_select_fold0_case_inputs(shards_dir, verify_sha256=verify_sha256))
    else:
        raw_cases.extend(
            [
                _make_synthetic_case_inputs(
                    case_id="syn_edge_L1_1d",
                    seq_len=1,
                    lineage_tax6=int(LineageTax6.UNKNOWN),
                    regime=ModalityRegime.SEQ_1D_ONLY,
                    seed=105,
                    n_eff=0.0,
                ),
                _make_synthetic_case_inputs(
                    case_id="syn_1d_msa_L33",
                    seq_len=33,
                    lineage_tax6=int(LineageTax6.BAC_GRAM_POS),
                    regime=ModalityRegime.SEQ_1D_MSA,
                    seed=106,
                    n_eff=2.5,
                ),
                _make_synthetic_case_inputs(
                    case_id="syn_1d_3d_L55",
                    seq_len=55,
                    lineage_tax6=int(LineageTax6.BAC_GRAM_NEG),
                    regime=ModalityRegime.SEQ_1D_3D,
                    seed=107,
                    n_eff=0.0,
                ),
                _make_synthetic_case_inputs(
                    case_id="syn_1d_msa_3d_nterm15_L72",
                    seq_len=72,
                    lineage_tax6=int(LineageTax6.EUK_NON_PLASTID),
                    regime=ModalityRegime.SEQ_1D_MSA_3D,
                    seed=108,
                    n_eff=31.0,
                    adversarial_mask_nterm_3d_aa=15,
                ),
            ]
        )

    serialized_cases: list[dict[str, Any]] = []
    for raw in raw_cases:
        regime = ModalityRegime(raw["regime"])
        r_idx = int(raw["regime_index"])
        tax6 = int(raw["lineage_tax6"])
        assert np.array_equal(raw["struct_3d_f32"][:, 5], raw["has_3d_col"].astype(np.float32))
        feats = build_features_numpy(
            raw["aa_u8"],
            raw["msa_profile_f32"],
            raw["has_msa_col"],
            raw["struct_3d_f32"],
            raw["has_3d_col"],
            tax6,
            n_eff=float(raw["n_eff"]),
            regime=regime,
            adversarial_mask_nterm_3d_aa=int(raw["adversarial_mask_nterm_3d_aa"]),
        )
        ref_0 = pytorch_infer_ensemble(
            [models[0]],
            feats,
            temperature=float(hdr0.crf_temperatures_f32[r_idx]),
            loc10_temperatures=hdr0.loc10_temperatures_f32[r_idx],
            memassoc4_temperatures=hdr0.memassoc4_temperatures_f32[r_idx],
            lineage_tax6=tax6,
        )
        ref_5 = (
            ref_0
            if (
                len(models) == 1
                and hdr0.crf_temperatures_f32 == hdr5.crf_temperatures_f32
                and hdr0.loc10_temperatures_f32 == hdr5.loc10_temperatures_f32
                and hdr0.memassoc4_temperatures_f32 == hdr5.memassoc4_temperatures_f32
            )
            else pytorch_infer_ensemble(
                models,
                feats,
                temperature=float(hdr5.crf_temperatures_f32[r_idx]),
                loc10_temperatures=hdr5.loc10_temperatures_f32[r_idx],
                memassoc4_temperatures=hdr5.memassoc4_temperatures_f32[r_idx],
                lineage_tax6=tax6,
            )
        )
        serialized_cases.append(
            {
                "case_id": raw["case_id"],
                "source_kind": raw["source_kind"],
                "regime": raw["regime"],
                "regime_index": r_idx,
                "seq_len": int(raw["seq_len"]),
                "lineage_tax6": tax6,
                "n_eff": float(raw["n_eff"]),
                "adversarial_mask_nterm_3d_aa": int(raw["adversarial_mask_nterm_3d_aa"]),
                "aa_u8": raw["aa_u8"].tolist(),
                "msa_profile_f32": raw["msa_profile_f32"].tolist(),
                "has_msa_col": raw["has_msa_col"].tolist(),
                "struct_3d_f32": raw["struct_3d_f32"].tolist(),
                "has_3d_col": raw["has_3d_col"].tolist(),
                "fold0_ref": _encode_ref_output(ref_0),
                "ensemble_5fold_ref": _encode_ref_output(ref_5),
            }
        )

    fixture_payload = {
        "format": "PVTOPO05_GOLDEN_PARITY_V1",
        "fold0_pvtopo": str(fold0_pvtopo_path.name),
        "ensemble_5fold_pvtopo": str(ensemble_pvtopo_path.name),
        "num_cases": len(serialized_cases),
        "cases": serialized_cases,
    }
    _atomic_write_json(out_json_path, fixture_payload)
    return verify_golden_parity_fixture_numpy(
        fixture_path=out_json_path,
        fold0_pvtopo_path=fold0_pvtopo_path,
        ensemble_pvtopo_path=ensemble_pvtopo_path,
    )


def verify_golden_parity_fixture_numpy(
    *,
    fixture_path: Path,
    fold0_pvtopo_path: Path,
    ensemble_pvtopo_path: Path,
    max_tol: float = 1.0e-4,
) -> dict[str, Any]:
    """Standalone pure-NumPy verifier asserting < 1e-4 parity vs PyTorch PVTOPO05 golden fixture."""
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    if fixture.get("format") != "PVTOPO05_GOLDEN_PARITY_V1":
        raise ValueError(
            f"Unsupported golden parity fixture format {fixture.get('format')!r} "
            "(expected 'PVTOPO05_GOLDEN_PARITY_V1')"
        )
    cases = fixture["cases"]

    worst: dict[str, Any] = {
        "fold0_max_abs_emissions": 0.0,
        "fold0_max_abs_log_z": 0.0,
        "fold0_max_abs_posteriors": 0.0,
        "fold0_max_abs_posteriors_state18": 0.0,
        "fold0_max_abs_cs_posteriors": 0.0,
        "fold0_max_abs_posteriors_latent23": 0.0,
        "fold0_max_abs_class_posteriors": 0.0,
        "fold0_max_abs_loc10_probs": 0.0,
        "fold0_max_abs_mem_assoc4_probs": 0.0,
        "ensemble_max_abs_emissions": 0.0,
        "ensemble_max_abs_log_z": 0.0,
        "ensemble_max_abs_posteriors": 0.0,
        "ensemble_max_abs_posteriors_state18": 0.0,
        "ensemble_max_abs_cs_posteriors": 0.0,
        "ensemble_max_abs_posteriors_latent23": 0.0,
        "ensemble_max_abs_class_posteriors": 0.0,
        "ensemble_max_abs_loc10_probs": 0.0,
        "ensemble_max_abs_mem_assoc4_probs": 0.0,
        "num_cases": len(cases),
        "all_viterbi_exact": True,
        "all_viterbi_state18_exact": True,
        "all_motif_spans_exact": True,
    }

    with MmapPvtopoModel(fold0_pvtopo_path) as m0, MmapPvtopoModel(ensemble_pvtopo_path) as m5:
        for case in cases:
            cid = str(case["case_id"])
            regime = ModalityRegime(case["regime"])
            r_idx = int(case["regime_index"])
            tax6 = int(case["lineage_tax6"])
            s3d = np.asarray(case["struct_3d_f32"], dtype=np.float32)
            h3d = np.asarray(case["has_3d_col"], dtype=np.float32)
            if not np.array_equal(s3d[:, 5], h3d):
                raise ValueError(f"{cid}: struct_3d_f32[:, 5] != has_3d_col invariant violated")

            feats = build_features_numpy(
                np.asarray(case["aa_u8"], dtype=np.uint8),
                np.asarray(case["msa_profile_f32"], dtype=np.float32),
                np.asarray(case["has_msa_col"], dtype=np.uint8),
                s3d,
                np.asarray(case["has_3d_col"], dtype=np.uint8),
                tax6,
                n_eff=float(case["n_eff"]),
                regime=regime,
                adversarial_mask_nterm_3d_aa=int(case["adversarial_mask_nterm_3d_aa"]),
            )

            for prefix, model, ref_key in (
                ("fold0", m0, "fold0_ref"),
                ("ensemble", m5, "ensemble_5fold_ref"),
            ):
                ref = case[ref_key]
                got = numpy_infer_pvtopo(model, feats, regime_index=r_idx, lineage_tax6=tax6)
                ref_emit = np.asarray(ref["emissions"], dtype=np.float32)
                ref_post = np.asarray(ref["state_posteriors"], dtype=np.float32)
                ref_post18 = np.asarray(ref["state_posteriors_state18"], dtype=np.float32)
                ref_cs = np.asarray(ref["cs_posteriors"], dtype=np.float32)
                ref_post_l23 = np.asarray(ref["state_posteriors_latent23"], dtype=np.float32)
                ref_cls = np.asarray(ref["class_posteriors"], dtype=np.float32)
                ref_loc10 = np.asarray(ref["loc10_probs"], dtype=np.float32)
                ref_mem4 = np.asarray(ref["mem_assoc4_probs"], dtype=np.float32)
                ref_log_z = float(ref["log_z"])

                d_emit = float(np.max(np.abs(got.emissions_f32 - ref_emit)))
                d_log_z = abs(got.log_z - ref_log_z)
                d_post = float(np.max(np.abs(got.state_posteriors_f32 - ref_post)))
                d_post18 = float(np.max(np.abs(got.state_posteriors_state18_f32 - ref_post18)))
                d_cs = float(np.max(np.abs(got.cs_posteriors_f32 - ref_cs)))
                d_post_l23 = float(
                    np.max(np.abs(got.state_posteriors_latent23_f32 - ref_post_l23))
                )
                d_cls = float(np.max(np.abs(got.class_posteriors_f32 - ref_cls)))
                d_conf = abs(got.class_confidence - float(ref["class_confidence"]))
                d_loc10 = float(np.max(np.abs(got.loc10_probs_f32 - ref_loc10)))
                d_mem4 = float(np.max(np.abs(got.mem_assoc4_probs_f32 - ref_mem4)))

                worst[f"{prefix}_max_abs_emissions"] = max(
                    float(worst[f"{prefix}_max_abs_emissions"]), d_emit
                )
                worst[f"{prefix}_max_abs_log_z"] = max(
                    float(worst[f"{prefix}_max_abs_log_z"]), d_log_z
                )
                worst[f"{prefix}_max_abs_posteriors"] = max(
                    float(worst[f"{prefix}_max_abs_posteriors"]), d_post
                )
                worst[f"{prefix}_max_abs_posteriors_state18"] = max(
                    float(worst[f"{prefix}_max_abs_posteriors_state18"]), d_post18
                )
                worst[f"{prefix}_max_abs_cs_posteriors"] = max(
                    float(worst[f"{prefix}_max_abs_cs_posteriors"]), d_cs
                )
                worst[f"{prefix}_max_abs_posteriors_latent23"] = max(
                    float(worst[f"{prefix}_max_abs_posteriors_latent23"]), d_post_l23
                )
                worst[f"{prefix}_max_abs_class_posteriors"] = max(
                    float(worst[f"{prefix}_max_abs_class_posteriors"]), d_cls
                )
                worst[f"{prefix}_max_abs_loc10_probs"] = max(
                    float(worst[f"{prefix}_max_abs_loc10_probs"]), d_loc10
                )
                worst[f"{prefix}_max_abs_mem_assoc4_probs"] = max(
                    float(worst[f"{prefix}_max_abs_mem_assoc4_probs"]), d_mem4
                )

                if (
                    d_emit >= max_tol
                    or d_log_z >= max_tol
                    or d_post >= max_tol
                    or d_post18 >= max_tol
                    or d_cs >= max_tol
                    or d_post_l23 >= max_tol
                    or d_cls >= max_tol
                    or d_conf >= max_tol
                    or d_loc10 >= max_tol
                    or d_mem4 >= max_tol
                ):
                    raise AssertionError(
                        f"Parity tolerance {max_tol} exceeded on {cid} ({prefix}): "
                        f"d_emit={d_emit:.3e}, d_log_z={d_log_z:.3e}, d_post={d_post:.3e}, "
                        f"d_post18={d_post18:.3e}, d_cs={d_cs:.3e}, d_cls={d_cls:.3e}, "
                        f"d_loc10={d_loc10:.3e}, d_mem4={d_mem4:.3e}"
                    )
                if got.viterbi_path != list(ref["viterbi_path"]):
                    raise AssertionError(f"Canonical 13-state Viterbi path mismatch on {cid} ({prefix})")
                if got.viterbi_path_state18 != list(ref["viterbi_path_state18"]):
                    raise AssertionError(f"State18 Viterbi path mismatch on {cid} ({prefix})")
                if got.viterbi_path_latent23 != list(ref["viterbi_path_latent23"]):
                    raise AssertionError(f"Latent 23-state Viterbi path mismatch on {cid} ({prefix})")
                if int(got.predicted_class) != int(ref["predicted_class"]):
                    raise AssertionError(f"Predicted class mismatch on {cid} ({prefix})")
                got_spans = [list(sp) if sp is not None else None for sp in got.motif_spans]
                if got_spans != list(ref["motif_spans"]):
                    raise AssertionError(
                        f"Motif spans mismatch on {cid} ({prefix}): {got_spans} != {ref['motif_spans']}"
                    )
    return worst


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and verify 64B-aligned PVTOPO05 weights (512 B header).")
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="1..=5 ordered fold checkpoints (fold_0 first)",
    )
    parser.add_argument("--out-ensemble", type=Path, required=True, help="Output .pvtopo path (K=1..=5)")
    parser.add_argument("--out-fold0", type=Path, help="Optional single-member fold_0 .pvtopo path")
    parser.add_argument("--out-golden-json", type=Path, help="Optional 8-case golden parity JSON path")
    parser.add_argument("--out-summary-json", type=Path, help="Optional export + parity summary JSON")
    parser.add_argument("--shards-dir", type=Path, help="Optional PVTSHD04 shards dir for Fold-0 golden cases")
    parser.add_argument(
        "--oof-json",
        type=Path,
        help="Optional OOF calibration JSON containing temperatures_f32[4], loc10_temperatures_f32[4][10], memassoc4_temperatures_f32[4][4]",
    )
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs=4,
        help="Explicit 4-regime CRF temperatures [1D, 1D+MSA, 1D+3D, 1D+MSA+3D]",
    )
    parser.add_argument("--skip-sha256", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    loc10_temps: list[list[float]] | None = None
    mem4_temps: list[list[float]] | None = None
    if args.temperatures is not None:
        raw_arg_t = [float(t) for t in args.temperatures]
        temps: tuple[float, float, float, float] = (
            raw_arg_t[0],
            raw_arg_t[1],
            raw_arg_t[2],
            raw_arg_t[3],
        )
    elif args.oof_json is not None:
        oof_data = json.loads(args.oof_json.read_text(encoding="utf-8"))
        raw_t = oof_data["temperatures_f32"]
        temps = (float(raw_t[0]), float(raw_t[1]), float(raw_t[2]), float(raw_t[3]))
        if "loc10_temperatures_f32" in oof_data:
            loc10_temps = oof_data["loc10_temperatures_f32"]
        if "memassoc4_temperatures_f32" in oof_data:
            mem4_temps = oof_data["memassoc4_temperatures_f32"]
    else:
        temps = _DEFAULT_CRF_TEMPS

    summary: dict[str, Any] = {
        "crf_temperatures_f32": list(temps),
        "ensemble": export_pvtopo_from_checkpoints(
            args.checkpoints,
            args.out_ensemble,
            temperatures_f32=temps,
            loc10_temperatures_f32=loc10_temps,
            memassoc4_temperatures_f32=mem4_temps,
        ),
    }
    fold0_path: Path | None = None
    if args.out_fold0 is not None:
        summary["fold0"] = export_pvtopo_from_checkpoints(
            [args.checkpoints[0]],
            args.out_fold0,
            temperatures_f32=temps,
            loc10_temperatures_f32=loc10_temps,
            memassoc4_temperatures_f32=mem4_temps,
        )
        fold0_path = args.out_fold0
    elif len(args.checkpoints) == 1:
        fold0_path = args.out_ensemble

    if args.out_golden_json is not None:
        if fold0_path is None:
            raise ValueError("--out-golden-json with K > 1 checkpoints requires --out-fold0")
        summary["golden_parity"] = generate_golden_parity_fixture(
            fold_checkpoints=args.checkpoints,
            fold0_pvtopo_path=fold0_path,
            ensemble_pvtopo_path=args.out_ensemble,
            out_json_path=args.out_golden_json,
            shards_dir=args.shards_dir,
            verify_sha256=not args.skip_sha256,
        )
    if args.out_summary_json is not None:
        _atomic_write_json(args.out_summary_json, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
