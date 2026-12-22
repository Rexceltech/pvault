# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy 64B-aligned PVTOPO01 binary weight exporter, mmap reader, pure-NumPy verifier, and golden parity fixture generator.

Module top-level imports strictly avoid PyTorch so MmapPvtopoModel and numpy_infer_pvtopo
execute as a standalone pure-NumPy zero-PyTorch reference implementation matching Phase 1 Rust.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    COARSE_TAX_CHANNELS,
    FEATURE_DIM,
    IDX_HAS_MSA,
    NUM_AA_TOKENS,
    NUM_CRF_STATES,
    PVTOPO_ALIGN,
    PVTOPO_HEADER_BYTES,
    PVTOPO_MAGIC,
    PVTOPO_MAX_BLOCKS,
    PVTOPO_MAX_MEMBERS,
    PVTOPO_MAX_MIN_TM_DURATION_AA,
    PVTOPO_TEMP_MAX,
    PVTOPO_TEMP_MIN,
    PVTOPO_VERSION_V1,
    PVTOPO_VERSION_V2,
    SLICE_3D,
    SLICE_MSA,
    SLICE_POS,
    SLICE_TAX,
    SORTING_STATE_TO_CLASS,
    STRUCT_3D_CHANNELS,
    UNKNOWN_AA_U8,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    ModalityRegime,
    PvtopoArchId,
    TopoProteinClass,
    crc32c,
)

# Exact 256-byte #[repr(C)] naturally aligned header (zero implicit padding).
# Byte 160 = min_tm_duration_aa (u8: 0 for v1 => D=1; 1..=32 for v2), bytes 161..256 = reserved[95].
_PVTOPO_HEADER_STRUCT = struct.Struct("<8sIIQQQ4fII32s8HHHHH13HBBBBBBfIB95s")
assert _PVTOPO_HEADER_STRUCT.size == PVTOPO_HEADER_BYTES

_ZERO_RESERVED_95 = b"\x00" * 95
_CANONICAL_LEGAL_END_MASK = 7695
_CANONICAL_NEXT_STATE_MASKS = (513, 1026, 2052, 4104, 3094, 34, 66, 1667, 1795, 514, 1025, 2056, 4100)
_ALPHA_TM_IN_TO_OUT = int(CrfState.ALPHA_TM_IN_TO_OUT)
_ALPHA_TM_OUT_TO_IN = int(CrfState.ALPHA_TM_OUT_TO_IN)
_NEG_INF_F32 = np.float32(-1.0e30)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_VEC_ERF = np.frompyfunc(math.erf, 1, 1)

_ALPHA_TM_STATES = frozenset({int(CrfState.ALPHA_TM_IN_TO_OUT), int(CrfState.ALPHA_TM_OUT_TO_IN)})
_BETA_OMP_STATES = frozenset({int(CrfState.BETA_OMP_IN_TO_OUT), int(CrfState.BETA_OMP_OUT_TO_IN)})
_SORTING_STATES = frozenset(int(s) for s in SORTING_STATE_TO_CLASS)


def align64(byte_len: int) -> int:
    """Rounds byte_len up to the next 64-byte cache-line boundary."""
    return ((byte_len + PVTOPO_ALIGN - 1) // PVTOPO_ALIGN) * PVTOPO_ALIGN


def _tensor_specs_for_a1(
    *,
    input_dim: int,
    channels: int,
    stem_kernel_size: int,
    kernel_size: int,
    num_blocks: int,
    expand_ratio: int,
    num_states: int,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Canonical ordered tensor (name, shape) specification for one pre-packed A1 member."""
    c_blocks = channels // 16
    exp_channels = channels * expand_ratio
    exp_blocks = exp_channels // 16

    specs: list[tuple[str, tuple[int, ...]]] = [
        ("stem_conv.weight", (stem_kernel_size, c_blocks, input_dim, 16)),
        ("stem_conv.bias", (channels,)),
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
    specs.extend(
        [
            ("out_ln.weight", (channels,)),
            ("out_ln.bias", (channels,)),
            ("head.weight", (num_states, channels)),
            ("head.bias", (num_states,)),
            ("crf.start_scores", (num_states,)),
            ("crf.end_scores", (num_states,)),
            ("crf.transitions", (num_states, num_states)),
        ]
    )
    return tuple(specs)


def compute_member_stride_bytes(
    *,
    input_dim: int,
    channels: int,
    stem_kernel_size: int,
    kernel_size: int,
    num_blocks: int,
    expand_ratio: int,
    num_states: int,
) -> int:
    """Computes exact 64B-aligned byte stride for one A1 member from header dimensions."""
    total = 0
    for _name, shape in _tensor_specs_for_a1(
        input_dim=input_dim,
        channels=channels,
        stem_kernel_size=stem_kernel_size,
        kernel_size=kernel_size,
        num_blocks=num_blocks,
        expand_ratio=expand_ratio,
        num_states=num_states,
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
        raise ValueError(f"PVTOPO01 invalid legal_start_mask: {legal_start_mask:#x}")
    if legal_end_mask == 0 or (legal_end_mask & ~valid_mask) != 0:
        raise ValueError(f"PVTOPO01 invalid legal_end_mask: {legal_end_mask:#x}")
    if len(next_state_masks) != num_states:
        raise ValueError(
            f"PVTOPO01 next_state_masks length {len(next_state_masks)} != {num_states}"
        )
    for idx, mask in enumerate(next_state_masks):
        if mask == 0 or (mask & ~valid_mask) != 0:
            raise ValueError(f"PVTOPO01 invalid next_state_masks[{idx}]: {mask:#x}")


@dataclass(frozen=True)
class PvtopoHeader:
    """Typed mirror of the 256-byte PVTOPO01 binary header with fail-closed validation."""

    version: int
    arch_id: PvtopoArchId
    payload_offset: int
    payload_bytes: int
    member_stride_bytes: int
    temperatures_f32: tuple[float, float, float, float]
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes
    dilations: tuple[int, ...]
    input_dim: int
    channels: int
    legal_start_mask: int
    legal_end_mask: int
    next_state_masks: tuple[int, ...]
    num_members: int
    num_states: int
    stem_kernel_size: int
    kernel_size: int
    num_blocks: int
    expand_ratio: int
    layer_norm_eps: float
    flags: int = 0
    min_tm_duration_aa: int = 1

    def __post_init__(self) -> None:
        if self.version not in (PVTOPO_VERSION_V1, PVTOPO_VERSION_V2):
            raise ValueError(
                f"PVTOPO01 unsupported version {self.version} "
                f"(expected {PVTOPO_VERSION_V1} or {PVTOPO_VERSION_V2})"
            )
        if self.version == PVTOPO_VERSION_V1 and self.min_tm_duration_aa != 1:
            raise ValueError(
                f"PVTOPO01 v1 requires resolved min_tm_duration_aa=1, got {self.min_tm_duration_aa}"
            )
        if (
            self.min_tm_duration_aa < 1
            or self.min_tm_duration_aa > PVTOPO_MAX_MIN_TM_DURATION_AA
        ):
            raise ValueError(
                f"PVTOPO01 min_tm_duration_aa {self.min_tm_duration_aa} "
                f"out of 1..={PVTOPO_MAX_MIN_TM_DURATION_AA}"
            )
        if self.arch_id is not PvtopoArchId.A1:
            raise ValueError(f"PVTOPO01 unsupported arch_id {self.arch_id!r}")
        if self.flags != 0:
            raise ValueError(f"PVTOPO01 unsupported non-zero flags {self.flags:#x}")
        if self.input_dim != FEATURE_DIM:
            raise ValueError(f"PVTOPO01 input_dim {self.input_dim} != {FEATURE_DIM}")
        if self.num_states != NUM_CRF_STATES:
            raise ValueError(f"PVTOPO01 num_states {self.num_states} != {NUM_CRF_STATES}")
        if self.channels < 16 or (self.channels % 16) != 0:
            raise ValueError(f"PVTOPO01 channels {self.channels} must be >= 16 and multiple of 16")
        if self.stem_kernel_size < 1 or (self.stem_kernel_size % 2) == 0:
            raise ValueError(f"PVTOPO01 stem_kernel_size {self.stem_kernel_size} must be odd >= 1")
        if self.kernel_size < 1 or (self.kernel_size % 2) == 0:
            raise ValueError(f"PVTOPO01 kernel_size {self.kernel_size} must be odd >= 1")
        if self.num_blocks < 1 or self.num_blocks > PVTOPO_MAX_BLOCKS:
            raise ValueError(f"PVTOPO01 num_blocks {self.num_blocks} out of 1..={PVTOPO_MAX_BLOCKS}")
        if self.expand_ratio < 1:
            raise ValueError(f"PVTOPO01 expand_ratio {self.expand_ratio} must be >= 1")
        if len(self.dilations) != PVTOPO_MAX_BLOCKS:
            raise ValueError(f"PVTOPO01 dilations must have length {PVTOPO_MAX_BLOCKS}")
        for idx in range(self.num_blocks):
            if self.dilations[idx] < 1:
                raise ValueError(f"PVTOPO01 active dilation[{idx}] must be >= 1, got {self.dilations[idx]}")
        for idx in range(self.num_blocks, PVTOPO_MAX_BLOCKS):
            if self.dilations[idx] != 0:
                raise ValueError(f"PVTOPO01 inactive dilation[{idx}] must be 0, got {self.dilations[idx]}")
        if not math.isfinite(self.layer_norm_eps) or self.layer_norm_eps <= 0.0:
            raise ValueError(f"PVTOPO01 layer_norm_eps must be finite > 0, got {self.layer_norm_eps!r}")
        if self.num_members < 1 or self.num_members > PVTOPO_MAX_MEMBERS:
            raise ValueError(
                f"PVTOPO01 num_members {self.num_members} out of 1..={PVTOPO_MAX_MEMBERS}"
            )
        if len(self.temperatures_f32) != 4:
            raise ValueError("PVTOPO01 temperatures_f32 must contain exactly 4 regime values")
        for idx, t_val in enumerate(self.temperatures_f32):
            if not math.isfinite(t_val) or t_val < PVTOPO_TEMP_MIN or t_val > PVTOPO_TEMP_MAX:
                raise ValueError(
                    f"PVTOPO01 temperatures_f32[{idx}]={t_val!r} outside [{PVTOPO_TEMP_MIN}, {PVTOPO_TEMP_MAX}]"
                )
        if len(self.payload_sha256) != 32:
            raise ValueError(f"PVTOPO01 payload_sha256 must be 32 bytes, got {len(self.payload_sha256)}")
        _validate_grammar_masks(
            self.legal_start_mask,
            self.legal_end_mask,
            self.next_state_masks,
            self.num_states,
        )
        if self.payload_offset != PVTOPO_HEADER_BYTES or (self.payload_offset % PVTOPO_ALIGN) != 0:
            raise ValueError(f"PVTOPO01 payload_offset {self.payload_offset} != {PVTOPO_HEADER_BYTES}")
        expected_stride = self.expected_member_stride()
        if self.member_stride_bytes != expected_stride or (self.member_stride_bytes % PVTOPO_ALIGN) != 0:
            raise ValueError(
                f"PVTOPO01 member_stride_bytes {self.member_stride_bytes} != expected {expected_stride}"
            )
        expected_payload = self.num_members * self.member_stride_bytes
        if self.payload_bytes != expected_payload or (self.payload_bytes % PVTOPO_ALIGN) != 0:
            raise ValueError(
                f"PVTOPO01 payload_bytes {self.payload_bytes} != expected {expected_payload}"
            )

    @property
    def active_dilations(self) -> tuple[int, ...]:
        return self.dilations[: self.num_blocks]

    def expected_member_stride(self) -> int:
        return compute_member_stride_bytes(
            input_dim=self.input_dim,
            channels=self.channels,
            stem_kernel_size=self.stem_kernel_size,
            kernel_size=self.kernel_size,
            num_blocks=self.num_blocks,
            expand_ratio=self.expand_ratio,
            num_states=self.num_states,
        )

    def pack(self) -> bytes:
        """Serializes the 256-byte header and populates exact Castagnoli header_crc32c."""
        hdr_min_tm_byte = 0 if self.version == PVTOPO_VERSION_V1 else self.min_tm_duration_aa
        raw_zero_crc = _PVTOPO_HEADER_STRUCT.pack(
            PVTOPO_MAGIC,
            self.version,
            int(self.arch_id),
            self.payload_offset,
            self.payload_bytes,
            self.member_stride_bytes,
            *self.temperatures_f32,
            self.payload_crc32c,
            0,
            self.payload_sha256,
            *self.dilations,
            self.input_dim,
            self.channels,
            self.legal_start_mask,
            self.legal_end_mask,
            *self.next_state_masks,
            self.num_members,
            self.num_states,
            self.stem_kernel_size,
            self.kernel_size,
            self.num_blocks,
            self.expand_ratio,
            self.layer_norm_eps,
            self.flags,
            hdr_min_tm_byte,
            _ZERO_RESERVED_95,
        )
        hdr_crc = crc32c(raw_zero_crc[64:256], init=crc32c(raw_zero_crc[0:60]))
        return raw_zero_crc[0:60] + struct.pack("<I", hdr_crc) + raw_zero_crc[64:256]

    @classmethod
    def from_bytes(cls, buf: bytes | bytearray | memoryview) -> PvtopoHeader:
        """Fail-closed deserialization and validation of a 256-byte PVTOPO01 header."""
        if len(buf) < PVTOPO_HEADER_BYTES:
            raise ValueError(f"PVTOPO01 buffer too short: {len(buf)} B (< {PVTOPO_HEADER_BYTES} B)")
        fields = _PVTOPO_HEADER_STRUCT.unpack_from(buf, 0)
        magic = fields[0]
        if magic != PVTOPO_MAGIC:
            raise ValueError(f"PVTOPO01 invalid magic {magic!r}")
        version = int(fields[1])
        arch_raw = int(fields[2])
        try:
            arch_id = PvtopoArchId(arch_raw)
        except ValueError as err:
            raise ValueError(f"PVTOPO01 unsupported arch_id {arch_raw}") from err

        payload_offset = int(fields[3])
        payload_bytes = int(fields[4])
        member_stride_bytes = int(fields[5])
        temperatures = (float(fields[6]), float(fields[7]), float(fields[8]), float(fields[9]))
        payload_crc = int(fields[10])
        stored_hdr_crc = int(fields[11])
        payload_sha256 = bytes(fields[12])
        dilations = tuple(int(v) for v in fields[13:21])
        input_dim = int(fields[21])
        channels = int(fields[22])
        legal_start_mask = int(fields[23])
        legal_end_mask = int(fields[24])
        next_state_masks = tuple(int(v) for v in fields[25:38])
        num_members = int(fields[38])
        num_states = int(fields[39])
        stem_kernel_size = int(fields[40])
        kernel_size = int(fields[41])
        num_blocks = int(fields[42])
        expand_ratio = int(fields[43])
        layer_norm_eps = float(fields[44])
        flags = int(fields[45])
        raw_min_tm = int(fields[46])
        reserved = bytes(fields[47])

        actual_hdr_crc = crc32c(buf[64:256], init=crc32c(buf[0:60]))
        if actual_hdr_crc != stored_hdr_crc:
            raise ValueError(
                f"PVTOPO01 header CRC32C mismatch (stored {stored_hdr_crc:#010x}, actual {actual_hdr_crc:#010x})"
            )
        if reserved != _ZERO_RESERVED_95:
            raise ValueError("PVTOPO01 header reserved[95] bytes must all be zero")

        if version == PVTOPO_VERSION_V1:
            if raw_min_tm != 0:
                raise ValueError(
                    f"PVTOPO01 v1 header byte[160] min_tm_duration_aa must be 0, got {raw_min_tm}"
                )
            resolved_min_tm = 1
        elif version == PVTOPO_VERSION_V2:
            if raw_min_tm < 1 or raw_min_tm > PVTOPO_MAX_MIN_TM_DURATION_AA:
                raise ValueError(
                    f"PVTOPO01 v2 header min_tm_duration_aa {raw_min_tm} "
                    f"out of 1..={PVTOPO_MAX_MIN_TM_DURATION_AA}"
                )
            resolved_min_tm = raw_min_tm
        else:
            raise ValueError(
                f"PVTOPO01 unsupported version {version} "
                f"(expected {PVTOPO_VERSION_V1} or {PVTOPO_VERSION_V2})"
            )

        return cls(
            version=version,
            arch_id=arch_id,
            payload_offset=payload_offset,
            payload_bytes=payload_bytes,
            member_stride_bytes=member_stride_bytes,
            temperatures_f32=temperatures,
            payload_crc32c=payload_crc,
            header_crc32c=stored_hdr_crc,
            payload_sha256=payload_sha256,
            dilations=dilations,
            input_dim=input_dim,
            channels=channels,
            legal_start_mask=legal_start_mask,
            legal_end_mask=legal_end_mask,
            next_state_masks=next_state_masks,
            num_members=num_members,
            num_states=num_states,
            stem_kernel_size=stem_kernel_size,
            kernel_size=kernel_size,
            num_blocks=num_blocks,
            expand_ratio=expand_ratio,
            layer_norm_eps=layer_norm_eps,
            flags=flags,
            min_tm_duration_aa=resolved_min_tm,
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "magic": PVTOPO_MAGIC.decode("ascii"),
            "version": self.version,
            "min_tm_duration_aa": self.min_tm_duration_aa,
            "arch_id": int(self.arch_id),
            "arch_name": self.arch_id.name,
            "num_members": self.num_members,
            "num_states": self.num_states,
            "input_dim": self.input_dim,
            "channels": self.channels,
            "stem_kernel_size": self.stem_kernel_size,
            "kernel_size": self.kernel_size,
            "num_blocks": self.num_blocks,
            "expand_ratio": self.expand_ratio,
            "dilations": list(self.dilations),
            "layer_norm_eps": self.layer_norm_eps,
            "flags": self.flags,
            "temperatures_f32": list(self.temperatures_f32),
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
class PvtopoBlockView:
    """Zero-copy read-only views for one dilated depthwise-separable block."""

    dwconv_weight: np.ndarray  # [K, C]
    dwconv_bias: np.ndarray  # [C]
    ln_weight: np.ndarray  # [C]
    ln_bias: np.ndarray  # [C]
    pw1_weight: np.ndarray  # [C*expand//16, C, 16]
    pw1_bias: np.ndarray  # [C*expand]
    pw2_weight: np.ndarray  # [C//16, C*expand, 16]
    pw2_bias: np.ndarray  # [C]


@dataclass(frozen=True)
class PvtopoMemberView:
    """Zero-copy read-only views for one complete A1 member inside a PVTOPO01 mmap."""

    stem_conv_weight: np.ndarray  # [K_stem, C//16, in_dim, 16]
    stem_conv_bias: np.ndarray  # [C]
    stem_ln_weight: np.ndarray  # [C]
    stem_ln_bias: np.ndarray  # [C]
    blocks: tuple[PvtopoBlockView, ...]
    out_ln_weight: np.ndarray  # [C]
    out_ln_bias: np.ndarray  # [C]
    head_weight: np.ndarray  # [S, C]
    head_bias: np.ndarray  # [S]
    crf_start_scores: np.ndarray  # [S]
    crf_end_scores: np.ndarray  # [S]
    crf_transitions: np.ndarray  # [S, S]
    tensor_offsets: dict[str, int]


class MmapPvtopoModel:
    """Zero-copy read-only mmap view over a validated PVTOPO01 binary weight file."""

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
                specs = _tensor_specs_for_a1(
                    input_dim=header.input_dim,
                    channels=header.channels,
                    stem_kernel_size=header.stem_kernel_size,
                    kernel_size=header.kernel_size,
                    num_blocks=header.num_blocks,
                    expand_ratio=header.expand_ratio,
                    num_states=header.num_states,
                )
                members_list: list[PvtopoMemberView] = []
                for m_idx in range(header.num_members):
                    member_base = header.payload_offset + m_idx * header.member_stride_bytes
                    if (member_base % PVTOPO_ALIGN) != 0:
                        raise ValueError(
                            f"{self.path.name}: member {m_idx} offset {member_base} not 64B aligned"
                        )
                    cursor = member_base
                    tensors: dict[str, np.ndarray] = {}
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
                        arr = np.frombuffer(mm, dtype="<f4", count=numel, offset=cursor).reshape(shape)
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
                    blocks = tuple(
                        PvtopoBlockView(
                            dwconv_weight=tensors[f"blocks.{b}.dwconv.weight"],
                            dwconv_bias=tensors[f"blocks.{b}.dwconv.bias"],
                            ln_weight=tensors[f"blocks.{b}.ln.weight"],
                            ln_bias=tensors[f"blocks.{b}.ln.bias"],
                            pw1_weight=tensors[f"blocks.{b}.pw1.weight"],
                            pw1_bias=tensors[f"blocks.{b}.pw1.bias"],
                            pw2_weight=tensors[f"blocks.{b}.pw2.weight"],
                            pw2_bias=tensors[f"blocks.{b}.pw2.bias"],
                        )
                        for b in range(header.num_blocks)
                    )
                    members_list.append(
                        PvtopoMemberView(
                            stem_conv_weight=tensors["stem_conv.weight"],
                            stem_conv_bias=tensors["stem_conv.bias"],
                            stem_ln_weight=tensors["stem_ln.weight"],
                            stem_ln_bias=tensors["stem_ln.bias"],
                            blocks=blocks,
                            out_ln_weight=tensors["out_ln.weight"],
                            out_ln_bias=tensors["out_ln.bias"],
                            head_weight=tensors["head.weight"],
                            head_bias=tensors["head.bias"],
                            crf_start_scores=tensors["crf.start_scores"],
                            crf_end_scores=tensors["crf.end_scores"],
                            crf_transitions=tensors["crf.transitions"],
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
# BLIS & Tap-First Weight Packing (matches PVMPNN01 v2 matmul_nt_packed)
# ---------------------------------------------------------------------------


def pack_linear_blis(weight: np.ndarray) -> np.ndarray:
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


def pack_stem_conv_blis(weight: np.ndarray) -> np.ndarray:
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


def pack_dwconv_tap_first(weight: np.ndarray) -> np.ndarray:
    """Packs depthwise Conv1d [C, 1, K] into tap-first [K, C] for contiguous SIMD FMA."""
    w = np.ascontiguousarray(weight, dtype="<f4")
    if w.ndim != 3 or w.shape[1] != 1:
        raise ValueError(f"pack_dwconv_tap_first expects [C, 1, K], got {w.shape}")
    return np.ascontiguousarray(w[:, 0, :].T, dtype="<f4")


# ---------------------------------------------------------------------------
# Pure-NumPy Zero-PyTorch Feature Builder, Backbone & CRF Reference Engine
# ---------------------------------------------------------------------------


def build_features_from_raw_numpy(
    aa_u8: np.ndarray,
    msa_profile_f32: np.ndarray,
    has_msa_col: np.ndarray,
    struct_3d_f32: np.ndarray,
    has_3d_col: np.ndarray,
    coarse_tax: int,
    *,
    regime: ModalityRegime,
    adversarial_mask_nterm_3d_aa: int = 0,
) -> np.ndarray:
    """Pure-NumPy [L, 59] float32 feature builder matching dataset.build_protein_feature_array."""
    aa = np.asarray(aa_u8, dtype=np.int64)
    seq_len = int(aa.shape[0])
    if seq_len <= 0:
        raise ValueError("Cannot build features for 0-length sequence")
    if np.any(aa < 0) or np.any(aa > UNKNOWN_AA_U8):
        raise ValueError(f"aa_u8 values must be in 0..={UNKNOWN_AA_U8}")
    if coarse_tax < 0 or coarse_tax >= COARSE_TAX_CHANNELS:
        raise ValueError(f"coarse_tax must be in 0..{COARSE_TAX_CHANNELS - 1}, got {coarse_tax}")

    msa = np.asarray(msa_profile_f32, dtype=np.float32)
    h_msa = np.asarray(has_msa_col, dtype=np.float32)
    s3d = np.asarray(struct_3d_f32, dtype=np.float32)
    h_3d = np.asarray(has_3d_col, dtype=np.float32)
    if msa.shape != (seq_len, 22) or h_msa.shape != (seq_len,):
        raise ValueError("MSA feature shape mismatch")
    if s3d.shape != (seq_len, STRUCT_3D_CHANNELS) or h_3d.shape != (seq_len,):
        raise ValueError("3D feature shape mismatch")

    feats = np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)
    feats[np.arange(seq_len), aa] = 1.0

    if regime.use_msa:
        mask_m = (h_msa > 0.5).astype(np.float32)
        feats[:, SLICE_MSA] = msa * mask_m[:, None]
        feats[:, IDX_HAS_MSA] = mask_m

    if regime.use_3d:
        mask_3d = (h_3d > 0.5).astype(np.float32)
        feats[:, SLICE_3D] = s3d * mask_3d[:, None]
        feats[:, SLICE_3D.start + 5] = mask_3d
        if adversarial_mask_nterm_3d_aa > 0:
            k = min(adversarial_mask_nterm_3d_aa, seq_len)
            feats[:k, SLICE_3D] = 0.0

    feats[:, SLICE_TAX.start + int(coarse_tax)] = 1.0

    pos = np.arange(seq_len, dtype=np.float32)
    feats[:, SLICE_POS.start + 0] = np.minimum(pos / np.float32(80.0), np.float32(1.0))
    feats[:, SLICE_POS.start + 1] = np.exp(-pos / np.float32(20.0))
    feats[:, SLICE_POS.start + 2] = np.exp(-pos / np.float32(60.0))
    feats[0, SLICE_POS.start + 3] = np.float32(1.0)
    feats[:, SLICE_POS.start + 4] = np.exp(-(np.float32(seq_len - 1) - pos) / np.float32(20.0))

    if not bool(np.all(np.isfinite(feats))):
        raise ValueError("Constructed input features contain non-finite values")
    return feats


def _numpy_gelu_exact(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian erf-GELU matching PyTorch F.gelu(..., approximate='none') in fp32."""
    erf_vals = np.asarray(_VEC_ERF((x * np.float32(_INV_SQRT2)).astype(np.float64)), dtype=np.float32)
    return np.asarray(np.float32(0.5) * x * (np.float32(1.0) + erf_vals), dtype=np.float32)


def _numpy_layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Exact fp32 LayerNorm over last axis (population variance ddof=0)."""
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True, dtype=np.float32)
    inv_std = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return np.asarray((diff * inv_std) * weight + bias, dtype=np.float32)


def _numpy_matmul_blis(x: np.ndarray, w_packed: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Channel-last linear projection directly consuming BLIS [N/16, K, 16] view."""
    out = np.tensordot(x, w_packed, axes=([1], [1])).reshape(x.shape[0], -1)
    return np.asarray(out + bias, dtype=np.float32)


def _numpy_forward_member(
    member: PvtopoMemberView,
    features: np.ndarray,
    header: PvtopoHeader,
) -> np.ndarray:
    """Pure-NumPy fp32 forward pass of one pre-packed A1 member over [L, 59] -> [L, 13]."""
    seq_len = int(features.shape[0])
    channels = header.channels
    stem_k = header.stem_kernel_size
    stem_pad = (stem_k - 1) // 2

    # 1. Stem Conv1d (zero-padded, tap-first BLIS panels, zero im2col)
    x = np.broadcast_to(member.stem_conv_bias, (seq_len, channels)).copy()
    for tap in range(stem_k):
        shift = tap - stem_pad
        if shift >= 0:
            n_valid = seq_len - shift
            if n_valid > 0:
                x[:n_valid] += np.tensordot(
                    features[shift:], member.stem_conv_weight[tap], axes=([1], [1])
                ).reshape(n_valid, channels)
        else:
            offset = -shift
            n_valid = seq_len - offset
            if n_valid > 0:
                x[offset:] += np.tensordot(
                    features[:n_valid], member.stem_conv_weight[tap], axes=([1], [1])
                ).reshape(n_valid, channels)

    x = _numpy_gelu_exact(
        _numpy_layer_norm(x, member.stem_ln_weight, member.stem_ln_bias, header.layer_norm_eps)
    )

    # 2. Dilated depthwise-separable residual blocks (tap-first [K, C], zero transpose)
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
        x = x + h

    # 3. Output LayerNorm + head [13, 128]
    x = _numpy_layer_norm(x, member.out_ln_weight, member.out_ln_bias, header.layer_norm_eps)
    return np.asarray(x @ member.head_weight.T + member.head_bias, dtype=np.float32)


def _numpy_masked_lse_axis(scores: np.ndarray, valid: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    any_valid = np.any(valid, axis=axis)
    safe = np.where(valid, scores, _NEG_INF_F32)
    max_vals = np.max(safe, axis=axis, keepdims=True)
    shifted = np.where(valid, safe - max_vals, _NEG_INF_F32)
    exp_sum = np.maximum(np.sum(np.exp(shifted), axis=axis), np.float32(1.0e-38))
    lse = np.squeeze(max_vals, axis=axis) + np.log(exp_sum)
    out = np.where(any_valid, lse, np.float32(0.0)).astype(np.float32, copy=False)
    return out, any_valid


def _numpy_grammar_bools(header: PvtopoHeader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = header.num_states
    start_allowed = np.array([bool((header.legal_start_mask >> i) & 1) for i in range(s)], dtype=np.bool_)
    end_allowed = np.array([bool((header.legal_end_mask >> i) & 1) for i in range(s)], dtype=np.bool_)
    trans_allowed = np.array(
        [[bool((header.next_state_masks[u] >> v) & 1) for v in range(s)] for u in range(s)],
        dtype=np.bool_,
    )
    return start_allowed, end_allowed, trans_allowed


def _numpy_expand_crf_spec(
    start_allowed: np.ndarray,
    end_allowed: np.ndarray,
    trans_allowed: np.ndarray,
    min_tm_duration_aa: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_base = int(start_allowed.shape[0])
    if min_tm_duration_aa <= 1:
        return np.arange(num_base, dtype=np.int64), start_allowed, end_allowed, trans_allowed

    d_min = int(min_tm_duration_aa)
    exp_to_base = list(range(num_base))
    tm9_steps = [_ALPHA_TM_IN_TO_OUT]
    for _ in range(1, d_min):
        tm9_steps.append(len(exp_to_base))
        exp_to_base.append(_ALPHA_TM_IN_TO_OUT)
    tm10_steps = [_ALPHA_TM_OUT_TO_IN]
    for _ in range(1, d_min):
        tm10_steps.append(len(exp_to_base))
        exp_to_base.append(_ALPHA_TM_OUT_TO_IN)

    num_exp = len(exp_to_base)
    s_exp = np.zeros((num_exp,), dtype=np.bool_)
    e_exp = np.zeros((num_exp,), dtype=np.bool_)
    t_exp = np.zeros((num_exp, num_exp), dtype=np.bool_)

    for b in range(num_base):
        s_exp[b] = bool(start_allowed[b])
        if b not in (_ALPHA_TM_IN_TO_OUT, _ALPHA_TM_OUT_TO_IN):
            e_exp[b] = bool(end_allowed[b])
    e_exp[tm9_steps[-1]] = bool(end_allowed[_ALPHA_TM_IN_TO_OUT])
    e_exp[tm10_steps[-1]] = bool(end_allowed[_ALPHA_TM_OUT_TO_IN])

    for u in range(num_base):
        if u in (_ALPHA_TM_IN_TO_OUT, _ALPHA_TM_OUT_TO_IN):
            continue
        for v in range(num_base):
            if bool(trans_allowed[u, v]):
                t_exp[u, v] = True

    for tm_b, steps in ((_ALPHA_TM_IN_TO_OUT, tm9_steps), (_ALPHA_TM_OUT_TO_IN, tm10_steps)):
        if bool(trans_allowed[tm_b, tm_b]):
            for k in range(d_min - 1):
                t_exp[steps[k], steps[k + 1]] = True
            t_exp[steps[-1], steps[-1]] = True
        for v in range(num_base):
            if v != tm_b and bool(trans_allowed[tm_b, v]):
                t_exp[steps[-1], v] = True

    return np.asarray(exp_to_base, dtype=np.int64), s_exp, e_exp, t_exp


def _numpy_crf_viterbi(
    emissions: np.ndarray,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    transitions: np.ndarray,
    start_allowed: np.ndarray,
    end_allowed: np.ndarray,
    trans_allowed: np.ndarray,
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
    emissions: np.ndarray,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    transitions: np.ndarray,
    start_allowed: np.ndarray,
    end_allowed: np.ndarray,
    trans_allowed: np.ndarray,
    *,
    temperature: float,
    min_tm_duration_aa: int = 1,
) -> tuple[np.ndarray, float]:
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


def _numpy_forward_log_z_only(
    emit_s: np.ndarray,
    start_s: np.ndarray,
    end_s: np.ndarray,
    trans_s: np.ndarray,
    s_al: np.ndarray,
    e_al: np.ndarray,
    t_al: np.ndarray,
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


def _numpy_is_canonical_subgraph(header: PvtopoHeader) -> bool:
    if (header.legal_end_mask & ~_CANONICAL_LEGAL_END_MASK) != 0:
        return False
    return all(
        (mask & ~cmask) == 0
        for mask, cmask in zip(header.next_state_masks, _CANONICAL_NEXT_STATE_MASKS, strict=True)
    )


def _numpy_class_automaton_spec(
    start_allowed: np.ndarray,
    end_allowed: np.ndarray,
    trans_allowed: np.ndarray,
    min_tm_duration_aa: int,
    protein_class: TopoProteinClass,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def _subset(states: list[int], allowed_starts: set[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k = len(states)
        s_m = np.array([bool(start_allowed[b]) and (b in allowed_starts) for b in states], dtype=np.bool_)
        e_m = np.array([bool(end_allowed[b]) for b in states], dtype=np.bool_)
        t_m = np.zeros((k, k), dtype=np.bool_)
        for i, u in enumerate(states):
            for j, v in enumerate(states):
                if bool(trans_allowed[u, v]):
                    t_m[i, j] = True
        return np.asarray(states, dtype=np.int64), s_m, e_m, t_m

    if protein_class is TopoProteinClass.GLOBULAR:
        return _subset([0, 1, 2, 3], {0, 1, 2, 3})
    if protein_class is TopoProteinClass.SEC_SPI:
        return _subset([4, 1, 2], {4})
    if protein_class is TopoProteinClass.SEC_SPII:
        return _subset([5, 1], {5})
    if protein_class is TopoProteinClass.TAT:
        return _subset([6, 1], {6})
    if protein_class is TopoProteinClass.MTP:
        return _subset([7, 0, 1], {7})
    if protein_class is TopoProteinClass.CTP:
        return _subset([8, 0, 1], {8})
    if protein_class is TopoProteinClass.ALPHA_TM:
        d_min = int(min_tm_duration_aa)
        pre_bases = [0, 1, 4, 5, 6, 7, 8]
        e2b: list[int] = list(pre_bases)
        pre_idx = {b: i for i, b in enumerate(pre_bases)}
        tm9_idx: list[int] = []
        for _ in range(d_min):
            tm9_idx.append(len(e2b))
            e2b.append(_ALPHA_TM_IN_TO_OUT)
        tm10_idx: list[int] = []
        for _ in range(d_min):
            tm10_idx.append(len(e2b))
            e2b.append(_ALPHA_TM_OUT_TO_IN)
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
        s_m[tm9_idx[0]] = bool(start_allowed[_ALPHA_TM_IN_TO_OUT])
        s_m[tm10_idx[0]] = bool(start_allowed[_ALPHA_TM_OUT_TO_IN])
        e_m[tm9_idx[-1]] = bool(end_allowed[_ALPHA_TM_IN_TO_OUT])
        e_m[tm10_idx[-1]] = bool(end_allowed[_ALPHA_TM_OUT_TO_IN])
        e_m[post0] = bool(end_allowed[0])
        e_m[post1] = bool(end_allowed[1])

        for u_b, u_i in pre_idx.items():
            for v_b, v_i in pre_idx.items():
                if bool(trans_allowed[u_b, v_b]):
                    t_m[u_i, v_i] = True
            if bool(trans_allowed[u_b, _ALPHA_TM_IN_TO_OUT]):
                t_m[u_i, tm9_idx[0]] = True
            if bool(trans_allowed[u_b, _ALPHA_TM_OUT_TO_IN]):
                t_m[u_i, tm10_idx[0]] = True
        for tm_b, steps in ((_ALPHA_TM_IN_TO_OUT, tm9_idx), (_ALPHA_TM_OUT_TO_IN, tm10_idx)):
            if bool(trans_allowed[tm_b, tm_b]):
                for k in range(d_min - 1):
                    t_m[steps[k], steps[k + 1]] = True
                t_m[steps[-1], steps[-1]] = True
            for v_b, v_i in post_idx.items():
                if bool(trans_allowed[tm_b, v_b]):
                    t_m[steps[-1], v_i] = True
        for u_b, u_i in post_idx.items():
            for v_b, v_i in post_idx.items():
                if bool(trans_allowed[u_b, v_b]):
                    t_m[u_i, v_i] = True
            if bool(trans_allowed[u_b, _ALPHA_TM_IN_TO_OUT]):
                t_m[u_i, tm9_idx[0]] = True
            if bool(trans_allowed[u_b, _ALPHA_TM_OUT_TO_IN]):
                t_m[u_i, tm10_idx[0]] = True
        return np.asarray(e2b, dtype=np.int64), s_m, e_m, t_m

    # BetaOmp 1-bit has_seen_beta product automaton
    e2b = [2, 3, 4, 11, 12, 2, 3]
    pre_idx = {2: 0, 3: 1, 4: 2}
    beta_idx = {11: 3, 12: 4}
    post_idx = {2: 5, 3: 6}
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
    emissions: np.ndarray,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    transitions: np.ndarray,
    start_allowed: np.ndarray,
    end_allowed: np.ndarray,
    trans_allowed: np.ndarray,
    *,
    header: PvtopoHeader,
    temperature: float,
) -> np.ndarray:
    if not _numpy_is_canonical_subgraph(header):
        raise ValueError(
            "Pure-NumPy class posteriors require a graph-disjoint subgraph of CrfGrammar.canonical()"
        )
    inv_t = np.float32(1.0 / temperature)
    emit_b = (emissions * inv_t).astype(np.float32, copy=False)
    start_b = (start_scores * inv_t).astype(np.float32, copy=False)
    end_b = (end_scores * inv_t).astype(np.float32, copy=False)
    trans_b = (transitions * inv_t).astype(np.float32, copy=False)

    log_zs = np.zeros((len(TopoProteinClass),), dtype=np.float32)
    valids = np.zeros((len(TopoProteinClass),), dtype=np.bool_)
    for cls in TopoProteinClass:
        e2b, s_m, e_m, t_m = _numpy_class_automaton_spec(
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


def _predict_primary_class_from_path(path: list[int]) -> TopoProteinClass:
    if not path:
        return TopoProteinClass.GLOBULAR
    if any(s in _BETA_OMP_STATES for s in path):
        return TopoProteinClass.BETA_OMP
    if any(s in _ALPHA_TM_STATES for s in path):
        return TopoProteinClass.ALPHA_TM
    first = path[0]
    if first in _SORTING_STATES:
        return SORTING_STATE_TO_CLASS[CrfState(first)]
    return TopoProteinClass.GLOBULAR


@dataclass(frozen=True)
class EnsembleInferenceOutput:
    """Complete deterministic output of single-member or multi-member PVTOPO01 inference."""

    emissions_f32: np.ndarray  # [L, 13]
    viterbi_path: list[int]
    log_z: float
    state_posteriors_f32: np.ndarray  # [L, 13]
    predicted_class: TopoProteinClass
    temperature: float
    class_posteriors_f32: np.ndarray  # [8]
    class_confidence: float


def numpy_infer_pvtopo(
    model: MmapPvtopoModel,
    features: np.ndarray,
    *,
    regime_index: int,
) -> EnsembleInferenceOutput:
    """Standalone pure-NumPy zero-PyTorch inference directly over a validated MmapPvtopoModel."""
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

    k_members = len(model.members)
    inv_k = np.float32(1.0 / float(k_members))
    emissions = np.zeros((feats.shape[0], header.num_states), dtype=np.float32)
    start_bar = np.zeros((header.num_states,), dtype=np.float32)
    end_bar = np.zeros((header.num_states,), dtype=np.float32)
    trans_bar = np.zeros((header.num_states, header.num_states), dtype=np.float32)

    for member in model.members:
        emissions += _numpy_forward_member(member, feats, header)
        start_bar += member.crf_start_scores
        end_bar += member.crf_end_scores
        trans_bar += member.crf_transitions

    emissions = (emissions * inv_k).astype(np.float32, copy=False)
    start_bar = (start_bar * inv_k).astype(np.float32, copy=False)
    end_bar = (end_bar * inv_k).astype(np.float32, copy=False)
    trans_bar = (trans_bar * inv_k).astype(np.float32, copy=False)

    start_allowed, end_allowed, trans_allowed = _numpy_grammar_bools(header)
    viterbi_path = _numpy_crf_viterbi(
        emissions,
        start_bar,
        end_bar,
        trans_bar,
        start_allowed,
        end_allowed,
        trans_allowed,
        min_tm_duration_aa=header.min_tm_duration_aa,
    )
    temperature = float(header.temperatures_f32[regime_index])
    posteriors, log_z = _numpy_crf_marginals(
        emissions,
        start_bar,
        end_bar,
        trans_bar,
        start_allowed,
        end_allowed,
        trans_allowed,
        temperature=temperature,
        min_tm_duration_aa=header.min_tm_duration_aa,
    )
    pred_class = _predict_primary_class_from_path(viterbi_path)
    class_posteriors = _numpy_crf_class_posteriors(
        emissions,
        start_bar,
        end_bar,
        trans_bar,
        start_allowed,
        end_allowed,
        trans_allowed,
        header=header,
        temperature=temperature,
    )
    return EnsembleInferenceOutput(
        emissions_f32=emissions,
        viterbi_path=viterbi_path,
        log_z=log_z,
        state_posteriors_f32=posteriors,
        predicted_class=pred_class,
        temperature=temperature,
        class_posteriors_f32=class_posteriors,
        class_confidence=float(class_posteriors[int(pred_class)]),
    )


# ---------------------------------------------------------------------------
# Atomic PVTOPO01 Exporter (Lazy PyTorch Import)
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


def _extract_packed_a1_member_tensors(model: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extracts and BLIS/tap-first packs all 59 tensors of an A1 TopoCrfModel."""
    from .constants import ArchKind
    from .models import DilatedConvBackbone, DilatedDepthwiseBlock

    if model.arch is not ArchKind.A1 or not isinstance(model.backbone, DilatedConvBackbone):
        raise ValueError(f"PVTOPO01 v1 export supports only A1 DilatedConvBackbone, got {model.arch!r}")

    bb = model.backbone
    if bb.stem_conv is None:
        raise ValueError("PVTOPO01 v1 export requires single-kernel stem_conv (not multiscale stem)")
    blocks_typed: list[DilatedDepthwiseBlock] = []
    for raw_blk in bb.blocks:
        if not isinstance(raw_blk, DilatedDepthwiseBlock):
            raise ValueError(f"Unexpected block type: {type(raw_blk).__name__}")
        blocks_typed.append(raw_blk)
    if any(blk.se is not None for blk in blocks_typed):
        raise ValueError("PVTOPO01 arch_id=1 (A1) forbids SE gates")
    if any(blk.global_ctx is not None for blk in blocks_typed):
        raise ValueError("PVTOPO01 arch_id=1 (A1) forbids global context gates")

    input_dim = int(bb.stem_conv.in_channels)
    channels = int(bb.stem_conv.out_channels)
    stem_k = int(bb.stem_conv.kernel_size[0])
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
    for blk in blocks_typed:
        if int(blk.dwconv.kernel_size[0]) != kernel_size:
            raise ValueError("All A1 blocks must share identical kernel_size")
        if int(blk.pw1.out_features) != expand_channels:
            raise ValueError("All A1 blocks must share identical expand_ratio")
        if float(blk.ln.eps) != ln_eps:
            raise ValueError("All LayerNorm modules must share identical eps")
    if float(bb.out_ln.eps) != ln_eps:
        raise ValueError("out_ln.eps must match stem_ln.eps")

    grammar = model.crf.grammar
    sd = {k: v.detach().cpu().to(dtype=bb.stem_conv.weight.dtype).numpy() for k, v in model.state_dict().items()}

    # Zero illegal CRF scores before serialization so dead entries never carry stale floats.
    start_s = np.ascontiguousarray(model.crf.start_scores.detach().cpu().numpy(), dtype="<f4").copy()
    end_s = np.ascontiguousarray(model.crf.end_scores.detach().cpu().numpy(), dtype="<f4").copy()
    trans_s = np.ascontiguousarray(model.crf.transitions.detach().cpu().numpy(), dtype="<f4").copy()
    start_allowed = np.array([bool((grammar.legal_start_mask >> i) & 1) for i in range(grammar.num_states)])
    end_allowed = np.array([bool((grammar.legal_end_mask >> i) & 1) for i in range(grammar.num_states)])
    trans_allowed = np.array(
        [[bool((grammar.next_state_masks[u] >> v) & 1) for v in range(grammar.num_states)] for u in range(grammar.num_states)]
    )
    start_s[~start_allowed] = np.float32(0.0)
    end_s[~end_allowed] = np.float32(0.0)
    trans_s[~trans_allowed] = np.float32(0.0)

    packed: dict[str, np.ndarray] = {
        "stem_conv.weight": pack_stem_conv_blis(sd["backbone.stem_conv.weight"]),
        "stem_conv.bias": np.ascontiguousarray(sd["backbone.stem_conv.bias"], dtype="<f4"),
        "stem_ln.weight": np.ascontiguousarray(sd["backbone.stem_ln.weight"], dtype="<f4"),
        "stem_ln.bias": np.ascontiguousarray(sd["backbone.stem_ln.bias"], dtype="<f4"),
    }
    for b in range(num_blocks):
        packed[f"blocks.{b}.dwconv.weight"] = pack_dwconv_tap_first(sd[f"backbone.blocks.{b}.dwconv.weight"])
        packed[f"blocks.{b}.dwconv.bias"] = np.ascontiguousarray(sd[f"backbone.blocks.{b}.dwconv.bias"], dtype="<f4")
        packed[f"blocks.{b}.ln.weight"] = np.ascontiguousarray(sd[f"backbone.blocks.{b}.ln.weight"], dtype="<f4")
        packed[f"blocks.{b}.ln.bias"] = np.ascontiguousarray(sd[f"backbone.blocks.{b}.ln.bias"], dtype="<f4")
        packed[f"blocks.{b}.pw1.weight"] = pack_linear_blis(sd[f"backbone.blocks.{b}.pw1.weight"])
        packed[f"blocks.{b}.pw1.bias"] = np.ascontiguousarray(sd[f"backbone.blocks.{b}.pw1.bias"], dtype="<f4")
        packed[f"blocks.{b}.pw2.weight"] = pack_linear_blis(sd[f"backbone.blocks.{b}.pw2.weight"])
        packed[f"blocks.{b}.pw2.bias"] = np.ascontiguousarray(sd[f"backbone.blocks.{b}.pw2.bias"], dtype="<f4")
    packed["out_ln.weight"] = np.ascontiguousarray(sd["backbone.out_ln.weight"], dtype="<f4")
    packed["out_ln.bias"] = np.ascontiguousarray(sd["backbone.out_ln.bias"], dtype="<f4")
    packed["head.weight"] = np.ascontiguousarray(sd["backbone.head.weight"], dtype="<f4")
    packed["head.bias"] = np.ascontiguousarray(sd["backbone.head.bias"], dtype="<f4")
    packed["crf.start_scores"] = start_s
    packed["crf.end_scores"] = end_s
    packed["crf.transitions"] = trans_s

    for name, arr in packed.items():
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite weight detected in tensor '{name}' prior to PVTOPO01 export")

    meta = {
        "input_dim": input_dim,
        "channels": channels,
        "stem_kernel_size": stem_k,
        "kernel_size": kernel_size,
        "num_blocks": num_blocks,
        "expand_ratio": expand_ratio,
        "dilations": dilations + (0,) * (PVTOPO_MAX_BLOCKS - num_blocks),
        "layer_norm_eps": ln_eps,
        "grammar": grammar,
        "min_tm_duration_aa": int(getattr(model, "min_tm_duration_aa", 1)),
    }
    return packed, meta


def export_pvtopo_from_models(
    models: list[Any],
    out_path: Path,
    *,
    temperatures_f32: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> dict[str, Any]:
    """Serializes 1..=5 A1 TopoCrfModels into an atomic, fail-closed, 64B-aligned PVTOPO01 file."""
    if not models or len(models) > PVTOPO_MAX_MEMBERS:
        raise ValueError(
            f"PVTOPO01 requires 1..={PVTOPO_MAX_MEMBERS} ensemble members, got {len(models)}"
        )
    temps = tuple(float(t) for t in temperatures_f32)
    if len(temps) != 4:
        raise ValueError(f"Expected 4 regime temperatures, got {len(temps)}")
    for idx, t_val in enumerate(temps):
        if not math.isfinite(t_val) or t_val < PVTOPO_TEMP_MIN or t_val > PVTOPO_TEMP_MAX:
            raise ValueError(
                f"temperatures_f32[{idx}]={t_val!r} outside [{PVTOPO_TEMP_MIN}, {PVTOPO_TEMP_MAX}]"
            )

    member_packs: list[dict[str, np.ndarray]] = []
    ref_meta: dict[str, Any] | None = None
    for idx, model in enumerate(models):
        packed, meta = _extract_packed_a1_member_tensors(model)
        if ref_meta is None:
            ref_meta = meta
        elif meta != ref_meta:
            raise ValueError(
                f"Ensemble member {idx} architecture/grammar metadata mismatches member 0"
            )
        member_packs.append(packed)

    assert ref_meta is not None
    grammar = ref_meta["grammar"]
    specs = _tensor_specs_for_a1(
        input_dim=ref_meta["input_dim"],
        channels=ref_meta["channels"],
        stem_kernel_size=ref_meta["stem_kernel_size"],
        kernel_size=ref_meta["kernel_size"],
        num_blocks=ref_meta["num_blocks"],
        expand_ratio=ref_meta["expand_ratio"],
        num_states=grammar.num_states,
    )
    stride = compute_member_stride_bytes(
        input_dim=ref_meta["input_dim"],
        channels=ref_meta["channels"],
        stem_kernel_size=ref_meta["stem_kernel_size"],
        kernel_size=ref_meta["kernel_size"],
        num_blocks=ref_meta["num_blocks"],
        expand_ratio=ref_meta["expand_ratio"],
        num_states=grammar.num_states,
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
    min_tm_duration_aa = int(ref_meta["min_tm_duration_aa"])
    wire_version = PVTOPO_VERSION_V2 if min_tm_duration_aa >= 2 else PVTOPO_VERSION_V1
    header = PvtopoHeader(
        version=wire_version,
        arch_id=PvtopoArchId.A1,
        payload_offset=PVTOPO_HEADER_BYTES,
        payload_bytes=payload_bytes,
        member_stride_bytes=stride,
        temperatures_f32=(temps[0], temps[1], temps[2], temps[3]),
        payload_crc32c=payload_crc,
        header_crc32c=0,
        payload_sha256=payload_sha,
        dilations=ref_meta["dilations"],
        input_dim=ref_meta["input_dim"],
        channels=ref_meta["channels"],
        legal_start_mask=grammar.legal_start_mask,
        legal_end_mask=grammar.legal_end_mask,
        next_state_masks=grammar.next_state_masks,
        num_members=num_members,
        num_states=grammar.num_states,
        stem_kernel_size=ref_meta["stem_kernel_size"],
        kernel_size=ref_meta["kernel_size"],
        num_blocks=ref_meta["num_blocks"],
        expand_ratio=ref_meta["expand_ratio"],
        layer_norm_eps=ref_meta["layer_norm_eps"],
        flags=0,
        min_tm_duration_aa=min_tm_duration_aa,
    )
    header_bytes = header.pack()
    full_bytes = bytearray(PVTOPO_HEADER_BYTES + payload_bytes)
    full_bytes[:PVTOPO_HEADER_BYTES] = header_bytes
    full_bytes[PVTOPO_HEADER_BYTES:] = payload_buf

    out_path = Path(out_path)
    _atomic_write_bytes(out_path, full_bytes)

    # Fail-closed post-write roundtrip verification via zero-copy mmap.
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
    temperatures_f32: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> dict[str, Any]:
    """Loads 1..=5 checkpoints on CPU and exports a validated PVTOPO01 binary file."""
    from .evaluate import load_checkpoint

    models = [load_checkpoint(Path(p))[0] for p in checkpoint_paths]
    return export_pvtopo_from_models(models, out_path, temperatures_f32=temperatures_f32)


# ---------------------------------------------------------------------------
# PyTorch Reference Ensemble Inference & 8-Case Golden Parity Fixture
# ---------------------------------------------------------------------------


def pytorch_infer_ensemble(
    models: list[Any],
    features: np.ndarray,
    *,
    temperature: float,
) -> EnsembleInferenceOutput:
    """Exact fp32 PyTorch Mean-Potential Product-of-Experts ensemble inference reference."""
    import torch

    from .crf import (
        crf_class_posteriors_from_potentials,
        crf_marginals_from_potentials,
        crf_viterbi_from_potentials,
    )

    if not models:
        raise ValueError("models list must be non-empty")
    feats_t = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).unsqueeze(0)
    lengths_t = torch.tensor([features.shape[0]], dtype=torch.int64)
    grammar = models[0].crf.grammar
    min_tm_duration_aa = int(getattr(models[0], "min_tm_duration_aa", 1))
    for idx, model in enumerate(models[1:], start=1):
        if int(getattr(model, "min_tm_duration_aa", 1)) != min_tm_duration_aa:
            raise ValueError(
                f"Ensemble member {idx} min_tm_duration_aa disagrees with member 0 ({min_tm_duration_aa})"
            )

    with torch.no_grad():
        emit_sum = torch.zeros((1, features.shape[0], grammar.num_states), dtype=torch.float32)
        start_sum = torch.zeros((grammar.num_states,), dtype=torch.float32)
        end_sum = torch.zeros((grammar.num_states,), dtype=torch.float32)
        trans_sum = torch.zeros((grammar.num_states, grammar.num_states), dtype=torch.float32)
        for model in models:
            model.eval()
            emit_sum += model.emit(feats_t, lengths_t).to(torch.float32)
            start_sum += model.crf.start_scores.detach().to(torch.float32)
            end_sum += model.crf.end_scores.detach().to(torch.float32)
            trans_sum += model.crf.transitions.detach().to(torch.float32)

        inv_k = 1.0 / float(len(models))
        emit_bar = emit_sum * inv_k
        start_bar = start_sum * inv_k
        end_bar = end_sum * inv_k
        trans_bar = trans_sum * inv_k

        paths = crf_viterbi_from_potentials(
            emit_bar,
            start_bar,
            end_bar,
            trans_bar,
            lengths_t,
            grammar,
            min_tm_duration_aa=min_tm_duration_aa,
        )
        post_t, log_z_t = crf_marginals_from_potentials(
            emit_bar,
            start_bar,
            end_bar,
            trans_bar,
            lengths_t,
            grammar,
            temperature=temperature,
            min_tm_duration_aa=min_tm_duration_aa,
        )
        cls_post_t = crf_class_posteriors_from_potentials(
            emit_bar,
            start_bar,
            end_bar,
            trans_bar,
            lengths_t,
            grammar,
            temperature=temperature,
            min_tm_duration_aa=min_tm_duration_aa,
        )

    viterbi_path = paths[0]
    pred_class = _predict_primary_class_from_path(viterbi_path)
    cls_post_np = cls_post_t[0].cpu().numpy().astype(np.float32, copy=True)
    return EnsembleInferenceOutput(
        emissions_f32=emit_bar[0].cpu().numpy().astype(np.float32, copy=True),
        viterbi_path=viterbi_path,
        log_z=float(log_z_t[0].item()),
        state_posteriors_f32=post_t[0].cpu().numpy().astype(np.float32, copy=True),
        predicted_class=pred_class,
        temperature=float(temperature),
        class_posteriors_f32=cls_post_np,
        class_confidence=float(cls_post_np[int(pred_class)]),
    )


def _encode_ref_output(out: EnsembleInferenceOutput) -> dict[str, Any]:
    return {
        "temperature": out.temperature,
        "emissions": out.emissions_f32.tolist(),
        "viterbi_path": out.viterbi_path,
        "log_z": out.log_z,
        "state_posteriors": out.state_posteriors_f32.tolist(),
        "predicted_class": int(out.predicted_class),
        "predicted_class_name": out.predicted_class.display_name,
        "class_posteriors": out.class_posteriors_f32.tolist(),
        "class_confidence": out.class_confidence,
    }


def _make_synthetic_case_inputs(
    *,
    case_id: str,
    seq_len: int,
    coarse_tax: int,
    regime: ModalityRegime,
    seed: int,
    adversarial_mask_nterm_3d_aa: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    aa_u8 = rng.integers(0, NUM_AA_TOKENS, size=seq_len, dtype=np.uint8)
    if seq_len >= 5:
        aa_u8[0] = 10  # initiator Met-like index
        aa_u8[-1] = UNKNOWN_AA_U8  # exercise unknown AA token

    raw_msa = rng.random((seq_len, 22), dtype=np.float32)
    raw_msa[:, :20] /= np.maximum(raw_msa[:, :20].sum(axis=1, keepdims=True), np.float32(1e-6))
    has_msa = np.ones((seq_len,), dtype=np.uint8)
    if seq_len >= 8:
        has_msa[2:4] = 0
    if not regime.use_msa:
        has_msa[:] = 0
    msa_profile = raw_msa * has_msa[:, None].astype(np.float32)

    raw_3d = np.zeros((seq_len, STRUCT_3D_CHANNELS), dtype=np.float32)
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
        "coarse_tax": int(coarse_tax),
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
    """Selects 4 deterministic compact non-oracle Fold-0 val chains covering all 4 regimes + N-term mask."""
    from .constants import PresenceFlags
    from .dataset import TopoShardCorpus

    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256, verify_section_crc32c=False) as corpus:
        _, val_refs = corpus.split_train_val(val_fold=0, recompute_transitive_folds=True)
        compact_refs = sorted(
            [r for r in val_refs if 40 <= r.seq_len <= 180],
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
            ("fold0_globular_1d_3d_nterm30_mask", pick(TopoProteinClass.GLOBULAR), ModalityRegime.SEQ_1D_3D, 30),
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
            msa_clean = np.ascontiguousarray(msa_f32, dtype=np.float32) * has_msa[:, None].astype(np.float32)
            # PVTOPO01 consumes the canonical v1 6-channel 3D slice even when sourced from PVTSHD02 (10-ch).
            s3d_v1 = s3d_f32[:, :STRUCT_3D_CHANNELS]
            s3d_clean = np.ascontiguousarray(s3d_v1, dtype=np.float32) * has_3d[:, None].astype(np.float32)
            s3d_clean[:, 5] = has_3d.astype(np.float32)
            out.append(
                {
                    "case_id": case_id,
                    "source_kind": "fold0_val",
                    "regime": regime.value,
                    "regime_index": list(ModalityRegime).index(regime),
                    "seq_len": int(ref.seq_len),
                    "coarse_tax": int(ref.coarse_tax),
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
    """Generates 8 deterministic golden parity cases (PyTorch refs) and verifies pure-NumPy parity."""
    from .evaluate import load_checkpoint

    models = [load_checkpoint(Path(p))[0] for p in fold_checkpoints]
    with MmapPvtopoModel(fold0_pvtopo_path) as m0, MmapPvtopoModel(ensemble_pvtopo_path) as m5:
        temps_0 = m0.header.temperatures_f32
        temps_5 = m5.header.temperatures_f32

    raw_cases: list[dict[str, Any]] = [
        _make_synthetic_case_inputs(
            case_id="syn_1d_only_L17",
            seq_len=17,
            coarse_tax=int(CoarseTaxonomy.EUK),
            regime=ModalityRegime.SEQ_1D_ONLY,
            seed=101,
        ),
        _make_synthetic_case_inputs(
            case_id="syn_1d_msa_L48",
            seq_len=48,
            coarse_tax=int(CoarseTaxonomy.BAC),
            regime=ModalityRegime.SEQ_1D_MSA,
            seed=102,
        ),
        _make_synthetic_case_inputs(
            case_id="syn_1d_3d_nterm20_mask_L64",
            seq_len=64,
            coarse_tax=int(CoarseTaxonomy.ARC),
            regime=ModalityRegime.SEQ_1D_3D,
            seed=103,
            adversarial_mask_nterm_3d_aa=20,
        ),
        _make_synthetic_case_inputs(
            case_id="syn_1d_msa_3d_L96",
            seq_len=96,
            coarse_tax=int(CoarseTaxonomy.UNKNOWN),
            regime=ModalityRegime.SEQ_1D_MSA_3D,
            seed=104,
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
                    coarse_tax=int(CoarseTaxonomy.UNKNOWN),
                    regime=ModalityRegime.SEQ_1D_ONLY,
                    seed=105,
                ),
                _make_synthetic_case_inputs(
                    case_id="syn_1d_msa_L33",
                    seq_len=33,
                    coarse_tax=int(CoarseTaxonomy.EUK),
                    regime=ModalityRegime.SEQ_1D_MSA,
                    seed=106,
                ),
                _make_synthetic_case_inputs(
                    case_id="syn_1d_3d_L55",
                    seq_len=55,
                    coarse_tax=int(CoarseTaxonomy.BAC),
                    regime=ModalityRegime.SEQ_1D_3D,
                    seed=107,
                ),
                _make_synthetic_case_inputs(
                    case_id="syn_1d_msa_3d_nterm15_L72",
                    seq_len=72,
                    coarse_tax=int(CoarseTaxonomy.EUK),
                    regime=ModalityRegime.SEQ_1D_MSA_3D,
                    seed=108,
                    adversarial_mask_nterm_3d_aa=15,
                ),
            ]
        )

    serialized_cases: list[dict[str, Any]] = []
    for raw in raw_cases:
        regime = ModalityRegime(raw["regime"])
        r_idx = int(raw["regime_index"])
        # Enforce struct_3d_f32[:, 5] == has_3d_col invariant.
        assert np.array_equal(raw["struct_3d_f32"][:, 5], raw["has_3d_col"].astype(np.float32))
        feats = build_features_from_raw_numpy(
            raw["aa_u8"],
            raw["msa_profile_f32"],
            raw["has_msa_col"],
            raw["struct_3d_f32"],
            raw["has_3d_col"],
            raw["coarse_tax"],
            regime=regime,
            adversarial_mask_nterm_3d_aa=raw["adversarial_mask_nterm_3d_aa"],
        )
        ref_0 = pytorch_infer_ensemble([models[0]], feats, temperature=float(temps_0[r_idx]))
        ref_5 = pytorch_infer_ensemble(models, feats, temperature=float(temps_5[r_idx]))
        serialized_cases.append(
            {
                "case_id": raw["case_id"],
                "source_kind": raw["source_kind"],
                "regime": raw["regime"],
                "regime_index": r_idx,
                "seq_len": int(raw["seq_len"]),
                "coarse_tax": int(raw["coarse_tax"]),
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
        "format": "PVTOPO01_GOLDEN_PARITY_V1",
        "fold0_pvtopo": str(fold0_pvtopo_path.name),
        "ensemble_5fold_pvtopo": str(ensemble_pvtopo_path.name),
        "num_cases": len(serialized_cases),
        "cases": serialized_cases,
    }
    _atomic_write_json(out_json_path, fixture_payload)
    summary = verify_golden_parity_fixture_numpy(
        fixture_path=out_json_path,
        fold0_pvtopo_path=fold0_pvtopo_path,
        ensemble_pvtopo_path=ensemble_pvtopo_path,
    )
    return summary


def verify_golden_parity_fixture_numpy(
    *,
    fixture_path: Path,
    fold0_pvtopo_path: Path,
    ensemble_pvtopo_path: Path,
    max_tol: float = 1.0e-4,
) -> dict[str, Any]:
    """Standalone pure-NumPy verifier asserting < 1e-4 parity vs PyTorch golden fixture."""
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    cases = fixture["cases"]

    worst = {
        "fold0_max_abs_emissions": 0.0,
        "fold0_max_abs_log_z": 0.0,
        "fold0_max_abs_posteriors": 0.0,
        "ensemble_max_abs_emissions": 0.0,
        "ensemble_max_abs_log_z": 0.0,
        "ensemble_max_abs_posteriors": 0.0,
        "num_cases": len(cases),
        "all_viterbi_exact": True,
    }

    with MmapPvtopoModel(fold0_pvtopo_path) as m0, MmapPvtopoModel(ensemble_pvtopo_path) as m5:
        for case in cases:
            cid = str(case["case_id"])
            regime = ModalityRegime(case["regime"])
            r_idx = int(case["regime_index"])
            s3d = np.asarray(case["struct_3d_f32"], dtype=np.float32)
            h3d = np.asarray(case["has_3d_col"], dtype=np.float32)
            if not np.array_equal(s3d[:, 5], h3d):
                raise ValueError(f"{cid}: struct_3d_f32[:, 5] != has_3d_col invariant violated")

            feats = build_features_from_raw_numpy(
                np.asarray(case["aa_u8"], dtype=np.uint8),
                np.asarray(case["msa_profile_f32"], dtype=np.float32),
                np.asarray(case["has_msa_col"], dtype=np.uint8),
                s3d,
                np.asarray(case["has_3d_col"], dtype=np.uint8),
                int(case["coarse_tax"]),
                regime=regime,
                adversarial_mask_nterm_3d_aa=int(case["adversarial_mask_nterm_3d_aa"]),
            )

            for prefix, model, ref_key in (
                ("fold0", m0, "fold0_ref"),
                ("ensemble", m5, "ensemble_5fold_ref"),
            ):
                ref = case[ref_key]
                got = numpy_infer_pvtopo(model, feats, regime_index=r_idx)
                ref_emit = np.asarray(ref["emissions"], dtype=np.float32)
                ref_post = np.asarray(ref["state_posteriors"], dtype=np.float32)
                ref_log_z = float(ref["log_z"])

                d_emit = float(np.max(np.abs(got.emissions_f32 - ref_emit)))
                d_log_z = abs(got.log_z - ref_log_z)
                d_post = float(np.max(np.abs(got.state_posteriors_f32 - ref_post)))

                worst[f"{prefix}_max_abs_emissions"] = max(
                    float(worst[f"{prefix}_max_abs_emissions"]), d_emit
                )
                worst[f"{prefix}_max_abs_log_z"] = max(
                    float(worst[f"{prefix}_max_abs_log_z"]), d_log_z
                )
                worst[f"{prefix}_max_abs_posteriors"] = max(
                    float(worst[f"{prefix}_max_abs_posteriors"]), d_post
                )
                if d_emit >= max_tol or d_log_z >= max_tol or d_post >= max_tol:
                    raise AssertionError(
                        f"Parity tolerance {max_tol} exceeded on {cid} ({prefix}): "
                        f"d_emit={d_emit:.3e}, d_log_z={d_log_z:.3e}, d_post={d_post:.3e}"
                    )
                if "class_posteriors" in ref:
                    ref_cls = np.asarray(ref["class_posteriors"], dtype=np.float32)
                    d_cls = float(np.max(np.abs(got.class_posteriors_f32 - ref_cls)))
                    if d_cls >= max_tol:
                        raise AssertionError(
                            f"Class posterior parity tolerance {max_tol} exceeded on {cid} ({prefix}): "
                            f"d_cls={d_cls:.3e}"
                        )
                if "class_confidence" in ref:
                    d_conf = abs(got.class_confidence - float(ref["class_confidence"]))
                    if d_conf >= max_tol:
                        raise AssertionError(
                            f"Class confidence parity tolerance {max_tol} exceeded on {cid} ({prefix}): "
                            f"d_conf={d_conf:.3e}"
                        )
                if got.viterbi_path != list(ref["viterbi_path"]):
                    raise AssertionError(f"Viterbi path mismatch on {cid} ({prefix})")
                if int(got.predicted_class) != int(ref["predicted_class"]):
                    raise AssertionError(f"Predicted class mismatch on {cid} ({prefix})")
    return worst


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and verify 64B-aligned PVTOPO01 weights.")
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="1..=5 ordered fold checkpoints (fold_0 first)",
    )
    parser.add_argument("--out-ensemble", type=Path, required=True, help="Output 5-fold .pvtopo path")
    parser.add_argument("--out-fold0", type=Path, help="Optional single-member fold_0 .pvtopo path")
    parser.add_argument("--out-golden-json", type=Path, help="Optional 8-case golden parity JSON path")
    parser.add_argument("--out-summary-json", type=Path, help="Optional export + parity summary JSON")
    parser.add_argument("--shards-dir", type=Path, help="Optional PVTSHD01 shards dir for Fold-0 golden cases")
    parser.add_argument(
        "--oof-json",
        type=Path,
        help="Optional OOF calibration JSON containing temperatures_f32[4]",
    )
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs=4,
        help="Explicit 4-regime temperatures [1D, 1D+MSA, 1D+3D, 1D+MSA+3D]",
    )
    parser.add_argument("--skip-sha256", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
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
    else:
        temps = (1.0, 1.0, 1.0, 1.0)

    summary: dict[str, Any] = {
        "temperatures_f32": list(temps),
        "ensemble": export_pvtopo_from_checkpoints(
            args.checkpoints, args.out_ensemble, temperatures_f32=temps
        ),
    }
    if args.out_fold0 is not None:
        summary["fold0"] = export_pvtopo_from_checkpoints(
            [args.checkpoints[0]], args.out_fold0, temperatures_f32=temps
        )
        if args.out_golden_json is not None:
            summary["golden_parity"] = generate_golden_parity_fixture(
                fold_checkpoints=args.checkpoints,
                fold0_pvtopo_path=args.out_fold0,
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
