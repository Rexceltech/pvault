# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy 64B-aligned PVVEP01 multi-member BLIS binary exporter, mmap reader,
pure-NumPy reference verifier, and Phase 3 Rust golden parity fixture generator.

Module top-level imports strictly avoid PyTorch so `MmapPvvepModel` and
`numpy_infer_pvvep` run as a standalone zero-PyTorch reference verifier.
"""

from __future__ import annotations

import argparse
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

from .constants import (
    ModalityRegime,
    NUM_AA_CHANNELS,
    PVVEP_ALIGN,
    PVVEP_DEFAULT_LN_EPS,
    PVVEP_ENSEMBLE_MEAN_POTTS,
    PVVEP_HEADER_BYTES,
    PVVEP_MAGIC,
    PVVEP_MAX_MEMBERS,
    PVVEP_VERSION,
    VEP_NODE_IN_DIM,
    VEP_NUM_INDEL_CHANNELS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
    compute_vep_edge_in_dim,
    crc32c,
)
from .features import (
    CompactSampleRecord,
    DualGraphConfig,
    build_compact_sample_numpy,
    compute_geom_features_numpy,
)

# Exact 256-byte #[repr(C)] naturally aligned PVVEP01 header (zero implicit padding).
_PVVEP_HEADER_STRUCT = struct.Struct("<8sIIQQQII32s12I3f2I108s")
assert _PVVEP_HEADER_STRUCT.size == PVVEP_HEADER_BYTES
_ZERO_RESERVED_108 = b"\x00" * 108
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_VEC_ERF = np.frompyfunc(math.erf, 1, 1)
_NEG_POOL_FILL = np.float32(-1.0e9)


def align64(byte_len: int) -> int:
    """Rounds byte_len upward to the next 64-byte cache-line boundary."""
    return ((byte_len + PVVEP_ALIGN - 1) // PVVEP_ALIGN) * PVVEP_ALIGN


def _fsync_parent_dir(path: Path) -> None:
    """Fsyncs parent directory after atomic rename (best-effort on filesystems supporting dir fsync)."""
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# BLIS PackedWeights Layout (`pvault_core::simd::blis_gemm::PackedWeights`)
# ---------------------------------------------------------------------------


def pack_linear_blis_packed_weights(weight: np.ndarray) -> np.ndarray:
    """Packs `[out_dim, in_dim]` into exact `PackedWeights` flat `<f4` buffer:
    `[out_dim // 16, in_dim, 16]` panels followed by contiguous unpadded row-major
    `[out_dim % 16, in_dim]` tail (`out_dim * in_dim` total float32 elements).
    """
    w = np.ascontiguousarray(weight, dtype="<f4")
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    out_dim, in_dim = w.shape
    n_panels = out_dim // 16
    n_tail = out_dim % 16
    parts: list[np.ndarray] = []
    if n_panels > 0:
        panels = np.ascontiguousarray(
            w[: n_panels * 16].reshape(n_panels, 16, in_dim).transpose(0, 2, 1),
            dtype="<f4",
        ).reshape(-1)
        parts.append(panels)
    if n_tail > 0:
        tail = np.ascontiguousarray(w[n_panels * 16 :], dtype="<f4").reshape(-1)
        parts.append(tail)
    return np.ascontiguousarray(np.concatenate(parts) if len(parts) > 1 else parts[0], dtype="<f4")


def blis_linear_numpy(
    x: np.ndarray,
    packed_w: np.ndarray,
    bias: np.ndarray | None,
    out_dim: int,
    in_dim: int,
) -> np.ndarray:
    """Executes fp32 linear projection directly from `PackedWeights` layout `[N/16, K, 16] + [N%16, K]`."""
    n_panels = out_dim // 16
    n_tail = out_dim % 16
    panel_elems = n_panels * in_dim * 16

    x2d = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, in_dim)
    m = x2d.shape[0]
    out = np.empty((m, out_dim), dtype=np.float32)

    if n_panels > 0:
        panels = packed_w[:panel_elems].reshape(n_panels, in_dim, 16)
        # Reconstruct [in_dim, n_panels * 16] cleanly via transpose for fast BLAS GEMM
        w_panels_t = panels.transpose(1, 0, 2).reshape(in_dim, n_panels * 16)
        out[:, : n_panels * 16] = x2d @ w_panels_t
    if n_tail > 0:
        tail = packed_w[panel_elems : panel_elems + n_tail * in_dim].reshape(n_tail, in_dim)
        out[:, n_panels * 16 :] = x2d @ tail.T

    if bias is not None:
        out += bias.astype(np.float32)[None, :]
    return out.reshape(*x.shape[:-1], out_dim)


# ---------------------------------------------------------------------------
# Canonical Inference-Only Member Tensor Specification (0 Aux Head Bytes!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorSpec:
    """Single tensor entry inside a 64B-aligned PVVEP01 member payload."""

    name: str
    numel: int
    packed_linear_shape: tuple[int, int] | None = None  # (out_dim, in_dim) if PackedWeights
    raw_shape: tuple[int, ...] = ()


def _tensor_specs_for_vep(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int,
    edge_in_dim: int,
) -> tuple[TensorSpec, ...]:
    """Canonical ordered tensor specs for one inference-only PVVEP01 member (strictly 0 aux heads)."""
    d = hidden_dim
    m = msg_dim
    ffn = ffn_dim
    jh = j_head_hidden
    gb = global_ctx_bottleneck

    def lin(name: str, out_d: int, in_d: int, has_bias: bool = True) -> list[TensorSpec]:
        res = [TensorSpec(f"{name}.weight", out_d * in_d, packed_linear_shape=(out_d, in_d))]
        if has_bias:
            res.append(TensorSpec(f"{name}.bias", out_d, raw_shape=(out_d,)))
        return res

    def ln(name: str, width: int) -> list[TensorSpec]:
        return [
            TensorSpec(f"{name}.weight", width, raw_shape=(width,)),
            TensorSpec(f"{name}.bias", width, raw_shape=(width,)),
        ]

    specs: list[TensorSpec] = []
    specs.extend(lin("node_proj", d, node_in_dim, True))
    specs.append(TensorSpec("modality_emb.weight", 3 * d, raw_shape=(3, d)))
    specs.extend(ln("node_ln", d))
    specs.extend(lin("edge_proj", d, edge_in_dim, True))
    specs.extend(ln("edge_ln", d))

    for l in range(num_layers):
        p = f"layers.{l}"
        specs.extend(ln(f"{p}.norm_node", d))
        specs.extend(ln(f"{p}.norm_edge", d))
        specs.extend(lin(f"{p}.w1_self", m, d, True))
        specs.extend(lin(f"{p}.w1_nbr", m, d, False))
        specs.extend(lin(f"{p}.w1_edge", m, d, False))
        specs.extend(lin(f"{p}.w2", m, m, True))
        specs.extend(lin(f"{p}.w3", d, m, True))
        specs.extend(lin(f"{p}.w_gate", d, m, True))
        specs.extend(lin(f"{p}.global_ctx.fc1", gb, d * 2, True))
        specs.extend(ln(f"{p}.global_ctx.ln", gb))
        specs.extend(lin(f"{p}.global_ctx.fc2", d * 2, gb, True))
        specs.extend(ln(f"{p}.norm_ffn", d))
        specs.extend(lin(f"{p}.ffn1", ffn, d, True))
        specs.extend(lin(f"{p}.ffn2", d, ffn, True))
        specs.extend(ln(f"{p}.norm_edge_node", d))
        specs.extend(lin(f"{p}.e1_self", m, d, True))
        specs.extend(lin(f"{p}.e1_nbr", m, d, False))
        specs.extend(lin(f"{p}.e1_edge", m, d, False))
        specs.extend(lin(f"{p}.e2", d, m, True))

    specs.extend(ln("out_node_ln", d))
    specs.extend(ln("out_edge_ln", d))
    specs.extend(lin("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(lin("head_j1", jh, d, True))
    specs.extend(lin("head_j2", NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, True))
    specs.extend(lin("head_indel", VEP_NUM_INDEL_CHANNELS, d, True))
    return tuple(specs)


def compute_member_stride_bytes(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int,
    edge_in_dim: int,
) -> int:
    """Computes exact 64B-aligned byte stride for one PVVEP01 member."""
    total = 0
    for spec in _tensor_specs_for_vep(
        hidden_dim=hidden_dim,
        msg_dim=msg_dim,
        ffn_dim=ffn_dim,
        j_head_hidden=j_head_hidden,
        global_ctx_bottleneck=global_ctx_bottleneck,
        num_layers=num_layers,
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
    ):
        total += align64(spec.numel * 4)
    return total


# ---------------------------------------------------------------------------
# Fail-Closed 256B PVVEP01 Header & Zero-Copy Mmap Reader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PvvepHeader:
    """Typed mirror of the 256-byte PVVEP01 binary header with fail-closed validation."""

    version: int
    flags: int
    payload_offset: int
    payload_bytes: int
    member_stride_bytes: int
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes
    num_members: int
    hidden_dim: int
    msg_dim: int
    ffn_dim: int
    j_head_hidden: int
    global_ctx_bottleneck: int
    num_layers: int
    k_neighbors: int
    node_in_dim: int
    edge_in_dim: int
    num_rbf: int
    max_rel_pos: int
    ln_eps: float
    rbf_d_min: float
    rbf_d_max: float
    aux_heads_exported: int = 0
    ensemble_combine_mode: int = PVVEP_ENSEMBLE_MEAN_POTTS

    def __post_init__(self) -> None:
        if self.version != PVVEP_VERSION:
            raise ValueError(f"PVVEP01 unsupported version {self.version} (expected {PVVEP_VERSION})")
        if self.flags != 0:
            raise ValueError(f"PVVEP01 unsupported non-zero flags {self.flags:#x}")
        if self.aux_heads_exported != 0:
            raise ValueError(f"PVVEP01 invariant violated: aux_heads_exported must be 0, got {self.aux_heads_exported}")
        if self.ensemble_combine_mode != PVVEP_ENSEMBLE_MEAN_POTTS:
            raise ValueError(f"PVVEP01 unsupported ensemble_combine_mode {self.ensemble_combine_mode}")
        if self.num_members < 1 or self.num_members > PVVEP_MAX_MEMBERS:
            raise ValueError(f"PVVEP01 num_members {self.num_members} out of 1..={PVVEP_MAX_MEMBERS}")
        for name, val in (
            ("hidden_dim", self.hidden_dim),
            ("msg_dim", self.msg_dim),
            ("ffn_dim", self.ffn_dim),
            ("j_head_hidden", self.j_head_hidden),
            ("global_ctx_bottleneck", self.global_ctx_bottleneck),
        ):
            if val < 16 or (val % 16) != 0:
                raise ValueError(f"PVVEP01 {name}={val} must be >= 16 and divisible by 16")
        if self.num_layers < 1:
            raise ValueError(f"PVVEP01 num_layers must be >= 1, got {self.num_layers}")
        if self.k_neighbors < 4:
            raise ValueError(f"PVVEP01 k_neighbors must be >= 4, got {self.k_neighbors}")
        if self.node_in_dim != VEP_NODE_IN_DIM:
            raise ValueError(f"PVVEP01 node_in_dim {self.node_in_dim} != {VEP_NODE_IN_DIM}")
        exp_edge_dim = compute_vep_edge_in_dim(self.num_rbf, self.max_rel_pos)
        if self.edge_in_dim != exp_edge_dim:
            raise ValueError(f"PVVEP01 edge_in_dim {self.edge_in_dim} != {exp_edge_dim}")
        if not math.isfinite(self.ln_eps) or self.ln_eps <= 0.0:
            raise ValueError(f"PVVEP01 invalid ln_eps {self.ln_eps!r}")
        if not (math.isfinite(self.rbf_d_min) and math.isfinite(self.rbf_d_max) and self.rbf_d_max > self.rbf_d_min):
            raise ValueError(f"PVVEP01 invalid RBF bounds [{self.rbf_d_min}, {self.rbf_d_max}]")
        if len(self.payload_sha256) != 32:
            raise ValueError(f"PVVEP01 payload_sha256 must be 32 bytes")
        if self.payload_offset != PVVEP_HEADER_BYTES or (self.payload_offset % PVVEP_ALIGN) != 0:
            raise ValueError(f"PVVEP01 payload_offset {self.payload_offset} != {PVVEP_HEADER_BYTES}")
        exp_stride = self.expected_member_stride()
        if self.member_stride_bytes != exp_stride or (self.member_stride_bytes % PVVEP_ALIGN) != 0:
            raise ValueError(f"PVVEP01 member_stride_bytes {self.member_stride_bytes} != {exp_stride}")
        exp_payload = self.num_members * self.member_stride_bytes
        if self.payload_bytes != exp_payload or (self.payload_bytes % PVVEP_ALIGN) != 0:
            raise ValueError(f"PVVEP01 payload_bytes {self.payload_bytes} != {exp_payload}")

    def expected_member_stride(self) -> int:
        return compute_member_stride_bytes(
            hidden_dim=self.hidden_dim,
            msg_dim=self.msg_dim,
            ffn_dim=self.ffn_dim,
            j_head_hidden=self.j_head_hidden,
            global_ctx_bottleneck=self.global_ctx_bottleneck,
            num_layers=self.num_layers,
            node_in_dim=self.node_in_dim,
            edge_in_dim=self.edge_in_dim,
        )

    def pack(self) -> bytes:
        raw_zero = _PVVEP_HEADER_STRUCT.pack(
            PVVEP_MAGIC,
            self.version,
            self.flags,
            self.payload_offset,
            self.payload_bytes,
            self.member_stride_bytes,
            self.payload_crc32c,
            0,
            self.payload_sha256,
            self.num_members,
            self.hidden_dim,
            self.msg_dim,
            self.ffn_dim,
            self.j_head_hidden,
            self.global_ctx_bottleneck,
            self.num_layers,
            self.k_neighbors,
            self.node_in_dim,
            self.edge_in_dim,
            self.num_rbf,
            self.max_rel_pos,
            self.ln_eps,
            self.rbf_d_min,
            self.rbf_d_max,
            self.aux_heads_exported,
            self.ensemble_combine_mode,
            _ZERO_RESERVED_108,
        )
        # header_crc32c spans bytes [0..44) || [48..256)
        hdr_crc = crc32c(raw_zero[48:PVVEP_HEADER_BYTES], init=crc32c(raw_zero[0:44]))
        return raw_zero[0:44] + struct.pack("<I", hdr_crc) + raw_zero[48:PVVEP_HEADER_BYTES]

    @classmethod
    def from_bytes(cls, buf: bytes | memoryview) -> PvvepHeader:
        if len(buf) < PVVEP_HEADER_BYTES:
            raise ValueError(f"PVVEP01 buffer too short: {len(buf)} B < {PVVEP_HEADER_BYTES} B")
        fields = _PVVEP_HEADER_STRUCT.unpack_from(buf, 0)
        magic = fields[0]
        if magic != PVVEP_MAGIC:
            raise ValueError(f"PVVEP01 invalid magic {magic!r}")
        stored_hdr_crc = int(fields[7])
        actual_hdr_crc = crc32c(buf[48:PVVEP_HEADER_BYTES], init=crc32c(buf[0:44]))
        if actual_hdr_crc != stored_hdr_crc:
            raise ValueError(
                f"PVVEP01 header CRC-32C mismatch (stored {stored_hdr_crc:#010x}, actual {actual_hdr_crc:#010x})"
            )
        reserved = bytes(fields[26])
        if reserved != _ZERO_RESERVED_108:
            raise ValueError("PVVEP01 header reserved[108] bytes must all be zero")
        return cls(
            version=int(fields[1]),
            flags=int(fields[2]),
            payload_offset=int(fields[3]),
            payload_bytes=int(fields[4]),
            member_stride_bytes=int(fields[5]),
            payload_crc32c=int(fields[6]),
            header_crc32c=stored_hdr_crc,
            payload_sha256=bytes(fields[8]),
            num_members=int(fields[9]),
            hidden_dim=int(fields[10]),
            msg_dim=int(fields[11]),
            ffn_dim=int(fields[12]),
            j_head_hidden=int(fields[13]),
            global_ctx_bottleneck=int(fields[14]),
            num_layers=int(fields[15]),
            k_neighbors=int(fields[16]),
            node_in_dim=int(fields[17]),
            edge_in_dim=int(fields[18]),
            num_rbf=int(fields[19]),
            max_rel_pos=int(fields[20]),
            ln_eps=float(fields[21]),
            rbf_d_min=float(fields[22]),
            rbf_d_max=float(fields[23]),
            aux_heads_exported=int(fields[24]),
            ensemble_combine_mode=int(fields[25]),
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "magic": PVVEP_MAGIC.rstrip(b"\x00").decode("ascii"),
            "version": self.version,
            "flags": self.flags,
            "num_members": self.num_members,
            "hidden_dim": self.hidden_dim,
            "msg_dim": self.msg_dim,
            "ffn_dim": self.ffn_dim,
            "j_head_hidden": self.j_head_hidden,
            "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "num_layers": self.num_layers,
            "k_neighbors": self.k_neighbors,
            "node_in_dim": self.node_in_dim,
            "edge_in_dim": self.edge_in_dim,
            "num_rbf": self.num_rbf,
            "max_rel_pos": self.max_rel_pos,
            "ln_eps": self.ln_eps,
            "rbf_d_min": self.rbf_d_min,
            "rbf_d_max": self.rbf_d_max,
            "aux_heads_exported": self.aux_heads_exported,
            "ensemble_combine_mode": self.ensemble_combine_mode,
            "payload_offset": self.payload_offset,
            "member_stride_bytes": self.member_stride_bytes,
            "payload_bytes": self.payload_bytes,
            "payload_crc32c": self.payload_crc32c,
            "header_crc32c": self.header_crc32c,
            "payload_sha256_hex": self.payload_sha256.hex(),
        }


@dataclass(frozen=True)
class PvvepMemberView:
    """Zero-copy read-only tensor dictionary for one PVVEP01 member (`owndata == False`)."""

    tensors: dict[str, np.ndarray]
    tensor_offsets: dict[str, int]


class MmapPvvepModel:
    """Zero-copy read-only mmap reader and fail-closed integrity validator for PVVEP01."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mmap: mmap.mmap | None = None
        self.header: PvvepHeader
        self.members: tuple[PvvepMemberView, ...] = ()
        try:
            file_size = os.fstat(self._file.fileno()).st_size
            if file_size < PVVEP_HEADER_BYTES:
                raise ValueError(f"{self.path.name}: file too short ({file_size} B < {PVVEP_HEADER_BYTES} B)")
            mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmap = mm
            view = memoryview(mm)
            try:
                header = PvvepHeader.from_bytes(view[:PVVEP_HEADER_BYTES])
                expected_size = header.payload_offset + header.payload_bytes
                if file_size != expected_size:
                    raise ValueError(f"{self.path.name}: file size {file_size} B != expected {expected_size} B")

                payload_view = view[header.payload_offset : expected_size]
                actual_crc = crc32c(payload_view)
                if actual_crc != header.payload_crc32c:
                    raise ValueError(
                        f"{self.path.name}: payload CRC-32C mismatch "
                        f"(stored {header.payload_crc32c:#010x}, actual {actual_crc:#010x})"
                    )
                actual_sha = hashlib.sha256(payload_view).digest()
                if actual_sha != header.payload_sha256:
                    raise ValueError(f"{self.path.name}: payload SHA-256 mismatch")

                specs = _tensor_specs_for_vep(
                    hidden_dim=header.hidden_dim,
                    msg_dim=header.msg_dim,
                    ffn_dim=header.ffn_dim,
                    j_head_hidden=header.j_head_hidden,
                    global_ctx_bottleneck=header.global_ctx_bottleneck,
                    num_layers=header.num_layers,
                    node_in_dim=header.node_in_dim,
                    edge_in_dim=header.edge_in_dim,
                )

                members_list: list[PvvepMemberView] = []
                for m_idx in range(header.num_members):
                    member_base = header.payload_offset + m_idx * header.member_stride_bytes
                    if (member_base % PVVEP_ALIGN) != 0:
                        raise ValueError(f"{self.path.name}: member {m_idx} unaligned")
                    cursor = member_base
                    tensors: dict[str, np.ndarray] = {}
                    offsets: dict[str, int] = {}
                    for spec in specs:
                        if (cursor % PVVEP_ALIGN) != 0:
                            raise ValueError(f"{self.path.name}: tensor {spec.name} unaligned")
                        raw_bytes = spec.numel * 4
                        padded_bytes = align64(raw_bytes)
                        arr = np.frombuffer(mm, dtype="<f4", count=spec.numel, offset=cursor)
                        if spec.raw_shape:
                            arr = arr.reshape(spec.raw_shape)
                        arr.flags.writeable = False
                        if not bool(np.all(np.isfinite(arr))):
                            raise ValueError(f"{self.path.name}: member {m_idx} tensor '{spec.name}' non-finite")
                        pad_bytes = padded_bytes - raw_bytes
                        if pad_bytes > 0 and any(view[cursor + raw_bytes : cursor + padded_bytes]):
                            raise ValueError(
                                f"{self.path.name}: member {m_idx} tensor '{spec.name}' non-zero 64B tail padding"
                            )
                        tensors[spec.name] = arr
                        offsets[spec.name] = cursor
                        cursor += padded_bytes
                    if cursor - member_base != header.member_stride_bytes:
                        raise ValueError(f"{self.path.name}: member {m_idx} stride mismatch")
                    members_list.append(PvvepMemberView(tensors=tensors, tensor_offsets=offsets))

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
            try:
                self._mmap.close()
            except BufferError:
                pass
        self._mmap = None

    def __enter__(self) -> MmapPvvepModel:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Pure-NumPy Zero-PyTorch Reference Inference Engine (`max |Delta| < 1e-4`)
# ---------------------------------------------------------------------------


def _gelu_exact_numpy(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    erf_vals = np.asarray(_VEC_ERF((x32 * np.float32(_INV_SQRT2)).astype(np.float64)), dtype=np.float64)
    return (0.5 * x32.astype(np.float64) * (1.0 + erf_vals)).astype(np.float32)


def _sigmoid_numpy(x: np.ndarray) -> np.ndarray:
    x32 = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x32))).astype(np.float32)


def _layer_norm_numpy(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    normed = (x32 - mean) / np.sqrt(var + np.float32(eps))
    return (normed * weight.astype(np.float32) + bias.astype(np.float32)).astype(np.float32)


def _infer_single_member_numpy(
    member: PvvepMemberView,
    hdr: PvvepHeader,
    node_in: np.ndarray,  # [L, 126]
    edge_in: np.ndarray,  # [L, K, E]
    regime: int,
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = member.tensors
    d = hdr.hidden_dim
    m = hdr.msg_dim
    ffn = hdr.ffn_dim
    jh = hdr.j_head_hidden
    gb = hdr.global_ctx_bottleneck
    eps = hdr.ln_eps
    seq_len, k = nbr_idx.shape
    em_f = edge_mask.astype(np.float32)[:, :, None]
    safe_nbr = np.where(edge_mask, nbr_idx, 0)
    deg = np.maximum(edge_mask.astype(np.float32).sum(axis=1, keepdims=True), 1.0)

    h = blis_linear_numpy(node_in, t["node_proj.weight"], t["node_proj.bias"], d, hdr.node_in_dim)
    h = h + t["modality_emb.weight"][int(regime)][None, :]
    h = _layer_norm_numpy(h, t["node_ln.weight"], t["node_ln.bias"], eps)

    e = blis_linear_numpy(edge_in, t["edge_proj.weight"], t["edge_proj.bias"], d, hdr.edge_in_dim)
    e = _layer_norm_numpy(e, t["edge_ln.weight"], t["edge_ln.bias"], eps) * em_f

    for l in range(hdr.num_layers):
        p = f"layers.{l}"
        h_n = _layer_norm_numpy(h, t[f"{p}.norm_node.weight"], t[f"{p}.norm_node.bias"], eps)
        e_n = _layer_norm_numpy(e, t[f"{p}.norm_edge.weight"], t[f"{p}.norm_edge.bias"], eps)

        m_self = blis_linear_numpy(h_n, t[f"{p}.w1_self.weight"], t[f"{p}.w1_self.bias"], m, d)[:, None, :]
        m_nbr_all = blis_linear_numpy(h_n, t[f"{p}.w1_nbr.weight"], None, m, d)
        m_nbr = m_nbr_all[safe_nbr]
        m_edge = blis_linear_numpy(e_n, t[f"{p}.w1_edge.weight"], None, m, d)

        m_mid = _gelu_exact_numpy(
            blis_linear_numpy(_gelu_exact_numpy(m_self + m_nbr + m_edge), t[f"{p}.w2.weight"], t[f"{p}.w2.bias"], m, m)
        )
        m_val = blis_linear_numpy(m_mid, t[f"{p}.w3.weight"], t[f"{p}.w3.bias"], d, m)
        m_gate = _sigmoid_numpy(blis_linear_numpy(m_mid, t[f"{p}.w_gate.weight"], t[f"{p}.w_gate.bias"], d, m))
        dh = ((m_gate * m_val) * em_f).sum(axis=1) / deg
        h = (h + dh).astype(np.float32)

        # Padding-isolated Global Context FiLM gate (single unpadded protein: all L positions valid)
        g_mean = h.mean(axis=0, keepdims=True)
        g_max = h.max(axis=0, keepdims=True) if seq_len > 0 else np.zeros((1, d), dtype=np.float32)
        ctx = np.concatenate([g_mean, g_max], axis=-1)  # [1, 2d]
        gc1 = blis_linear_numpy(ctx, t[f"{p}.global_ctx.fc1.weight"], t[f"{p}.global_ctx.fc1.bias"], gb, d * 2)
        gc1 = _gelu_exact_numpy(_layer_norm_numpy(gc1, t[f"{p}.global_ctx.ln.weight"], t[f"{p}.global_ctx.ln.bias"], eps))
        gc2 = blis_linear_numpy(gc1, t[f"{p}.global_ctx.fc2.weight"], t[f"{p}.global_ctx.fc2.bias"], d * 2, gb)
        gamma_raw, beta = gc2[:, :d], gc2[:, d:]
        h = (h * (2.0 * _sigmoid_numpy(gamma_raw)) + beta).astype(np.float32)

        # Node FFN
        h_ffn = _layer_norm_numpy(h, t[f"{p}.norm_ffn.weight"], t[f"{p}.norm_ffn.bias"], eps)
        h_ffn = _gelu_exact_numpy(blis_linear_numpy(h_ffn, t[f"{p}.ffn1.weight"], t[f"{p}.ffn1.bias"], ffn, d))
        h_ffn = blis_linear_numpy(h_ffn, t[f"{p}.ffn2.weight"], t[f"{p}.ffn2.bias"], d, ffn)
        h = (h + h_ffn).astype(np.float32)

        # Factored edge update
        h_en = _layer_norm_numpy(h, t[f"{p}.norm_edge_node.weight"], t[f"{p}.norm_edge_node.bias"], eps)
        e_self = blis_linear_numpy(h_en, t[f"{p}.e1_self.weight"], t[f"{p}.e1_self.bias"], m, d)[:, None, :]
        e_nbr = blis_linear_numpy(h_en, t[f"{p}.e1_nbr.weight"], None, m, d)[safe_nbr]
        e_edge = blis_linear_numpy(e_n, t[f"{p}.e1_edge.weight"], None, m, d)
        de = blis_linear_numpy(_gelu_exact_numpy(e_self + e_nbr + e_edge), t[f"{p}.e2.weight"], t[f"{p}.e2.bias"], d, m)
        e = ((e + de) * em_f).astype(np.float32)

    h_out = _layer_norm_numpy(h, t["out_node_ln.weight"], t["out_node_ln.bias"], eps)
    e_out = _layer_norm_numpy(e, t["out_edge_ln.weight"], t["out_edge_ln.bias"], eps) * em_f

    h_raw = blis_linear_numpy(h_out, t["head_h.weight"], t["head_h.bias"], NUM_AA_CHANNELS, d)
    h_i = (h_raw - h_raw.mean(axis=-1, keepdims=True)).astype(np.float32)

    j_mid = _gelu_exact_numpy(blis_linear_numpy(e_out, t["head_j1.weight"], t["head_j1.bias"], jh, d))
    j_raw = blis_linear_numpy(j_mid, t["head_j2.weight"], t["head_j2.bias"], NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh)
    j_raw = j_raw.reshape(seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)

    recip_mask = (rev_edge_slot >= 0) & edge_mask
    safe_j = np.where(recip_mask, nbr_idx, 0)
    safe_rev = np.where(recip_mask, rev_edge_slot, 0)
    j_rev = j_raw[safe_j, safe_rev]  # [L, K, 20, 20]
    j_sym = 0.5 * (j_raw + np.swapaxes(j_rev, -1, -2))
    j_sym = j_sym - j_sym.mean(axis=-1, keepdims=True)
    j_sym = j_sym - j_sym.mean(axis=-2, keepdims=True)
    j_ij = (j_sym * recip_mask.astype(np.float32)[:, :, None, None]).astype(np.float32)

    indel_logits = blis_linear_numpy(h_out, t["head_indel.weight"], t["head_indel.bias"], VEP_NUM_INDEL_CHANNELS, d)
    return h_i, j_ij, indel_logits.astype(np.float32)


def numpy_infer_pvvep(
    model: MmapPvvepModel,
    sample: CompactSampleRecord,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs pure-NumPy zero-PyTorch multi-member PVVEP01 inference returning `(h_i, J_ij, indel_logits)`."""
    hdr = model.header
    torsions, edge_in = compute_geom_features_numpy(
        coord_n_ca_c_o=sample.coord_n_ca_c_o,
        coord_mask=sample.coord_mask,
        nbr_idx=sample.nbr_idx,
        edge_mask=sample.edge_mask,
        has_3d_edge=sample.has_3d_edge,
        rev_edge_slot=sample.rev_edge_slot,
        apc_mi_val=sample.apc_mi_val,
        num_rbf=hdr.num_rbf,
        max_rel_pos=hdr.max_rel_pos,
    )
    node_in = np.concatenate([sample.base_node_feat.astype(np.float32), torsions], axis=-1)

    h_acc = None
    j_acc = None
    ind_acc = None
    for member in model.members:
        h_m, j_m, ind_m = _infer_single_member_numpy(
            member=member,
            hdr=hdr,
            node_in=node_in,
            edge_in=edge_in,
            regime=int(sample.regime),
            nbr_idx=sample.nbr_idx,
            edge_mask=sample.edge_mask,
            rev_edge_slot=sample.rev_edge_slot,
        )
        if h_acc is None:
            h_acc = h_m.astype(np.float64)
            j_acc = j_m.astype(np.float64)
            ind_acc = ind_m.astype(np.float64)
        else:
            h_acc += h_m
            j_acc += j_m
            ind_acc += ind_m

    inv_m = 1.0 / float(len(model.members))
    assert h_acc is not None and j_acc is not None and ind_acc is not None
    return (
        (h_acc * inv_m).astype(np.float32),
        (j_acc * inv_m).astype(np.float32),
        (ind_acc * inv_m).astype(np.float32),
    )


def numpy_single_mutant_delta_e(
    h_i: np.ndarray,  # [L, 20]
    J_ij: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    wt_aa: np.ndarray,  # [L] uint8
) -> np.ndarray:
    """Pure-NumPy exact O(L*K) single-mutant Delta-E matrix `[L, 20]`."""
    seq_len, k = nbr_idx.shape
    safe_j = np.where(edge_mask, nbr_idx, 0)
    nbr_aa = wt_aa[safe_j].astype(np.int64)
    valid_nbr = edge_mask & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
    safe_aa = np.where(valid_nbr, nbr_aa, 0)

    ii = np.arange(seq_len)[:, None]
    kk = np.arange(k)[None, :]
    j_col = J_ij[ii, kk, :, safe_aa]  # [L, K, 20]
    cond = h_i.astype(np.float32) + (j_col * valid_nbr[:, :, None].astype(np.float32)).sum(axis=1)
    valid_wt = (wt_aa >= 0) & (wt_aa < NUM_AA_CHANNELS)
    safe_wt = np.where(valid_wt, wt_aa.astype(np.int64), 0)
    wt_val = cond[np.arange(seq_len), safe_wt][:, None]
    return ((cond - wt_val) * valid_wt[:, None].astype(np.float32)).astype(np.float32)


def numpy_multi_mutant_delta_e(
    h_i: np.ndarray,
    J_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    wt_aa: np.ndarray,
    mutations: list[tuple[int, int]],
) -> float:
    """Pure-NumPy exact analytic multi-mutant Delta-E matching `model.score_multi_mutant_delta_e`."""
    if not mutations:
        return 0.0
    mut_map = {int(pos): int(aa) for pos, aa in mutations}
    single = numpy_single_mutant_delta_e(h_i, J_ij, nbr_idx, edge_mask, wt_aa)
    total = sum(float(single[pos, aa]) for pos, aa in mut_map.items())
    epistasis = 0.0
    for pos_i, m_i in mut_map.items():
        w_i = int(wt_aa[pos_i])
        if w_i < 0 or w_i >= NUM_AA_CHANNELS:
            continue
        for slot in range(nbr_idx.shape[1]):
            if not bool(edge_mask[pos_i, slot]):
                continue
            pos_j = int(nbr_idx[pos_i, slot])
            if pos_j not in mut_map:
                continue
            w_j = int(wt_aa[pos_j])
            if w_j < 0 or w_j >= NUM_AA_CHANNELS:
                continue
            m_j = mut_map[pos_j]
            epistasis += float(
                J_ij[pos_i, slot, m_i, m_j]
                - J_ij[pos_i, slot, m_i, w_j]
                - J_ij[pos_i, slot, w_i, m_j]
                + J_ij[pos_i, slot, w_i, w_j]
            )
    return total + 0.5 * epistasis


# ---------------------------------------------------------------------------
# Checkpoint Loading & Atomic PVVEP01 Export (Lazy PyTorch Import Only Here!)
# ---------------------------------------------------------------------------


def _unwrap_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
    """Strips any `torch.compile` `_orig_mod.` prefix for portable serialization."""
    return {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in sd.items()
    }


def load_checkpoint_weights_for_export(
    ckpt_path: str | Path,
    *,
    use_raw_weights: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Loads `(model_cfg_dict, fp32_numpy_state_dict)` using authoritative EMA weights unless opted out."""
    import torch

    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    model_cfg = dict(payload["model_config"])
    if not use_raw_weights and payload.get("ema_state_dict") is not None:
        raw_sd = payload["ema_state_dict"]
    else:
        raw_sd = payload["model_state_dict"]
    unwrapped = _unwrap_state_dict(raw_sd)
    np_sd: dict[str, np.ndarray] = {}
    for k, v in unwrapped.items():
        if k.startswith("aux_"):
            continue  # Strictly exclude all 5 training-only privileged auxiliary heads!
        np_sd[k] = v.detach().to(dtype=torch.float32, device="cpu").numpy()
    return model_cfg, np_sd


def export_pvvep_binary(
    checkpoints: list[str | Path],
    out_path: str | Path,
    *,
    use_raw_weights: bool = False,
    verify_samples: list[CompactSampleRecord] | None = None,
    out_golden_json: str | Path | None = None,
    out_meta_json: str | Path | None = None,
    parity_tol: float = 1.0e-4,
    model_license: str = "CC-BY-NC-4.0",
) -> dict[str, Any]:
    """Atomically exports `1..=5` trained checkpoints to 64B-aligned PVVEP01 and verifies PyTorch parity."""
    if not (1 <= len(checkpoints) <= PVVEP_MAX_MEMBERS):
        raise ValueError(f"PVVEP01 requires 1..={PVVEP_MAX_MEMBERS} checkpoints, got {len(checkpoints)}")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".tmp_{out_p.name}.{os.getpid()}")

    cfgs: list[dict[str, Any]] = []
    state_dicts: list[dict[str, np.ndarray]] = []
    for cp in checkpoints:
        cfg, sd = load_checkpoint_weights_for_export(cp, use_raw_weights=use_raw_weights)
        cfgs.append(cfg)
        state_dicts.append(sd)

    ref_cfg = cfgs[0]
    for idx, c in enumerate(cfgs[1:], start=1):
        for key in (
            "hidden_dim",
            "msg_dim",
            "ffn_dim",
            "j_head_hidden",
            "global_ctx_bottleneck",
            "num_layers",
            "k_neighbors",
            "num_rbf",
            "max_rel_pos",
            "ln_eps",
        ):
            if c[key] != ref_cfg[key]:
                raise ValueError(f"Ensemble member {idx} config mismatch on {key}: {c[key]} != {ref_cfg[key]}")

    hidden_dim = int(ref_cfg["hidden_dim"])
    msg_dim = int(ref_cfg["msg_dim"])
    ffn_dim = int(ref_cfg["ffn_dim"])
    j_head_hidden = int(ref_cfg["j_head_hidden"])
    global_ctx_bottleneck = int(ref_cfg["global_ctx_bottleneck"])
    num_layers = int(ref_cfg["num_layers"])
    k_neighbors = int(ref_cfg["k_neighbors"])
    num_rbf = int(ref_cfg["num_rbf"])
    max_rel_pos = int(ref_cfg["max_rel_pos"])
    ln_eps = float(ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS))
    edge_in_dim = compute_vep_edge_in_dim(num_rbf, max_rel_pos)

    specs = _tensor_specs_for_vep(
        hidden_dim=hidden_dim,
        msg_dim=msg_dim,
        ffn_dim=ffn_dim,
        j_head_hidden=j_head_hidden,
        global_ctx_bottleneck=global_ctx_bottleneck,
        num_layers=num_layers,
        node_in_dim=VEP_NODE_IN_DIM,
        edge_in_dim=edge_in_dim,
    )
    member_stride = compute_member_stride_bytes(
        hidden_dim=hidden_dim,
        msg_dim=msg_dim,
        ffn_dim=ffn_dim,
        j_head_hidden=j_head_hidden,
        global_ctx_bottleneck=global_ctx_bottleneck,
        num_layers=num_layers,
        node_in_dim=VEP_NODE_IN_DIM,
        edge_in_dim=edge_in_dim,
    )

    payload = bytearray()
    for m_idx, sd in enumerate(state_dicts):
        # Double-check zero aux head leakage
        for k in sd:
            if k.startswith("aux_"):
                raise ValueError(f"Member {m_idx} leaked training-only aux tensor {k}")
        member_start = len(payload)
        for spec in specs:
            if spec.name not in sd:
                raise KeyError(f"Member {m_idx} missing required inference weight '{spec.name}'")
            arr = sd[spec.name]
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Member {m_idx} weight '{spec.name}' contains non-finite values")
            if spec.packed_linear_shape is not None:
                out_d, in_d = spec.packed_linear_shape
                if arr.shape != (out_d, in_d):
                    raise ValueError(f"Weight '{spec.name}' shape {arr.shape} != {(out_d, in_d)}")
                packed = pack_linear_blis_packed_weights(arr)
            else:
                if arr.shape != spec.raw_shape:
                    raise ValueError(f"Tensor '{spec.name}' shape {arr.shape} != {spec.raw_shape}")
                packed = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
            raw = packed.tobytes()
            padded_len = align64(len(raw))
            payload.extend(raw)
            if padded_len > len(raw):
                payload.extend(b"\x00" * (padded_len - len(raw)))
        if len(payload) - member_start != member_stride:
            raise AssertionError("Internal member stride mismatch during export")

    payload_bytes = bytes(payload)
    payload_crc = crc32c(payload_bytes)
    payload_sha = hashlib.sha256(payload_bytes).digest()

    header = PvvepHeader(
        version=PVVEP_VERSION,
        flags=0,
        payload_offset=PVVEP_HEADER_BYTES,
        payload_bytes=len(payload_bytes),
        member_stride_bytes=member_stride,
        payload_crc32c=payload_crc,
        header_crc32c=0,
        payload_sha256=payload_sha,
        num_members=len(state_dicts),
        hidden_dim=hidden_dim,
        msg_dim=msg_dim,
        ffn_dim=ffn_dim,
        j_head_hidden=j_head_hidden,
        global_ctx_bottleneck=global_ctx_bottleneck,
        num_layers=num_layers,
        k_neighbors=k_neighbors,
        node_in_dim=VEP_NODE_IN_DIM,
        edge_in_dim=edge_in_dim,
        num_rbf=num_rbf,
        max_rel_pos=max_rel_pos,
        ln_eps=ln_eps,
        rbf_d_min=VEP_RBF_D_MIN,
        rbf_d_max=VEP_RBF_D_MAX,
        aux_heads_exported=0,
        ensemble_combine_mode=PVVEP_ENSEMBLE_MEAN_POTTS,
    )
    packed_hdr = header.pack()

    parity_report: dict[str, Any] = {}
    golden_cases: list[dict[str, Any]] = []
    try:
        with open(tmp_p, "wb") as fh:
            fh.write(packed_hdr)
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())

        # Fail-closed read-back verification + PyTorch-vs-NumPy parity check BEFORE atomic cutover!
        with MmapPvvepModel(tmp_p) as mmap_model:
            if verify_samples:
                parity_report, golden_cases = _verify_pytorch_vs_numpy_parity(
                    mmap_model=mmap_model,
                    ref_cfg=ref_cfg,
                    state_dicts=state_dicts,
                    samples=verify_samples,
                    parity_tol=parity_tol,
                )
        os.replace(tmp_p, out_p)
        _fsync_parent_dir(out_p)
    except BaseException:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        raise

    full_sha256 = _sha256_file_stream(out_p)
    with MmapPvvepModel(out_p) as final_m:
        meta = final_m.header.to_metadata_dict()
    meta["file_bytes"] = out_p.stat().st_size
    meta["file_sha256_hex"] = full_sha256
    meta["weights_source"] = "raw" if use_raw_weights else "ema_if_present"
    meta["model_license"] = model_license
    meta["license_document"] = "LICENSE-MODEL.md"
    meta["commercial_license_contact"] = "support@rexceltech.com"
    meta["parity"] = parity_report

    if out_meta_json is not None:
        mp = Path(out_meta_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = mp.with_name(f".tmp_{mp.name}.{os.getpid()}")
        try:
            with open(tmp_m, "wb") as fh:
                fh.write((json.dumps(meta, indent=2) + "\n").encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_m, mp)
            _fsync_parent_dir(mp)
        except BaseException:
            tmp_m.unlink(missing_ok=True)
            raise

    if out_golden_json is not None and golden_cases:
        gp = Path(out_golden_json)
        gp.parent.mkdir(parents=True, exist_ok=True)
        tmp_g = gp.with_name(f".tmp_{gp.name}.{os.getpid()}")
        golden_payload = {
            "format": "PVVEP01_GOLDEN_PARITY_V1",
            "pvvep_metadata": meta,
            "cases": golden_cases,
        }
        try:
            with open(tmp_g, "wb") as fh:
                fh.write((json.dumps(golden_payload, indent=2) + "\n").encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_g, gp)
            _fsync_parent_dir(gp)
        except BaseException:
            tmp_g.unlink(missing_ok=True)
            raise

    return meta


def _verify_pytorch_vs_numpy_parity(
    *,
    mmap_model: MmapPvvepModel,
    ref_cfg: dict[str, Any],
    state_dicts: list[dict[str, np.ndarray]],
    samples: list[CompactSampleRecord],
    parity_tol: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch

    from .features import collate_vep_batch
    from .model import (
        VepModelConfig,
        VepPottsGnn,
        score_multi_mutant_delta_e,
        score_single_mutant_delta_e,
    )

    cfg = VepModelConfig.from_dict(ref_cfg)
    torch_models: list[VepPottsGnn] = []
    for sd in state_dicts:
        m = VepPottsGnn(cfg)
        # Load inference weights strictly (aux heads remain untouched and unused in forward(return_aux=False))
        missing, unexpected = m.load_state_dict(
            {k: torch.from_numpy(v.copy()) for k, v in sd.items()},
            strict=False,
        )
        non_aux_missing = [k for k in missing if not k.startswith("aux_")]
        if non_aux_missing or unexpected:
            raise ValueError(f"Parity state_dict mismatch: missing={non_aux_missing}, unexpected={unexpected}")
        m.eval()
        torch_models.append(m)

    max_dh = 0.0
    max_dj = 0.0
    max_dind = 0.0
    max_dde_single = 0.0
    max_dde_multi = 0.0
    golden_cases: list[dict[str, Any]] = []

    with torch.no_grad():
        for sample in samples:
            batch = collate_vep_batch([sample])
            h_pt = None
            j_pt = None
            ind_pt = None
            for tm in torch_models:
                out = tm(batch, return_aux=False)
                if h_pt is None:
                    h_pt = out.h_i[0].to(torch.float64)
                    j_pt = out.J_ij[0].to(torch.float64)
                    ind_pt = out.indel_logits[0].to(torch.float64)
                else:
                    h_pt += out.h_i[0].to(torch.float64)
                    j_pt += out.J_ij[0].to(torch.float64)
                    ind_pt += out.indel_logits[0].to(torch.float64)
            inv_m = 1.0 / float(len(torch_models))
            assert h_pt is not None and j_pt is not None and ind_pt is not None
            h_pt_f = (h_pt * inv_m).to(torch.float32)
            j_pt_f = (j_pt * inv_m).to(torch.float32)
            ind_pt_f = (ind_pt * inv_m).to(torch.float32)

            h_np, j_np, ind_np = numpy_infer_pvvep(mmap_model, sample)

            dh = float(np.max(np.abs(h_pt_f.numpy() - h_np)))
            dj = float(np.max(np.abs(j_pt_f.numpy() - j_np)))
            dind = float(np.max(np.abs(ind_pt_f.numpy() - ind_np)))

            de_pt = score_single_mutant_delta_e(
                h_pt_f.unsqueeze(0),
                j_pt_f.unsqueeze(0),
                batch["nbr_idx"],
                batch["edge_mask"],
                batch["aa_u8"],
            )[0].numpy()
            de_np = numpy_single_mutant_delta_e(h_np, j_np, sample.nbr_idx, sample.edge_mask, sample.aa_u8)
            dde_s = float(np.max(np.abs(de_pt - de_np)))

            # Multi-mutant parity on 2 valid canonical sites
            valid_pos = [i for i, a in enumerate(sample.aa_u8.tolist()) if 0 <= a < NUM_AA_CHANNELS]
            muts: list[tuple[int, int]] = []
            if len(valid_pos) >= 2:
                p0, p1 = valid_pos[0], valid_pos[min(3, len(valid_pos) - 1)]
                muts = [(p0, (int(sample.aa_u8[p0]) + 1) % 20), (p1, (int(sample.aa_u8[p1]) + 2) % 20)]
            dm_pt = score_multi_mutant_delta_e(
                h_pt_f, j_pt_f, batch["nbr_idx"][0], batch["edge_mask"][0], batch["aa_u8"][0], muts
            )
            dm_np = numpy_multi_mutant_delta_e(h_np, j_np, sample.nbr_idx, sample.edge_mask, sample.aa_u8, muts)
            dde_m = abs(dm_pt - dm_np)

            max_dh = max(max_dh, dh)
            max_dj = max(max_dj, dj)
            max_dind = max(max_dind, dind)
            max_dde_single = max(max_dde_single, dde_s)
            max_dde_multi = max(max_dde_multi, dde_m)

            golden_cases.append(
                {
                    "accession": sample.accession,
                    "regime": sample.regime.name,
                    "seq_len": sample.seq_len,
                    "h_i_first3": h_np[:3].round(6).tolist(),
                    "indel_first3": ind_np[:3].round(6).tolist(),
                    "single_delta_e_first3": de_np[:3].round(6).tolist(),
                    "multi_mutations": [[p, a] for p, a in muts],
                    "multi_delta_e": round(dm_np, 6),
                    "max_abs_diff": {
                        "h_i": dh,
                        "J_ij": dj,
                        "indel_logits": dind,
                        "single_delta_e": dde_s,
                        "multi_delta_e": dde_m,
                    },
                }
            )

    overall_max = max(max_dh, max_dj, max_dind, max_dde_single, max_dde_multi)
    if overall_max >= parity_tol:
        raise AssertionError(
            f"PVVEP01 PyTorch-vs-NumPy parity failed: max |Delta| = {overall_max:.3e} >= {parity_tol:.3e} "
            f"(h={max_dh:.3e}, J={max_dj:.3e}, indel={max_dind:.3e}, dE1={max_dde_single:.3e}, dEM={max_dde_multi:.3e})"
        )
    return (
        {
            "num_cases": len(samples),
            "max_abs_diff_h_i": max_dh,
            "max_abs_diff_J_ij": max_dj,
            "max_abs_diff_indel": max_dind,
            "max_abs_diff_single_delta_e": max_dde_single,
            "max_abs_diff_multi_delta_e": max_dde_multi,
            "overall_max_abs_diff": overall_max,
            "tolerance": parity_tol,
            "passed": True,
        },
        golden_cases,
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Export 1..=5 PVVEP01 checkpoints to 64B-aligned BLIS binary.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="1..=5 .pt checkpoint paths")
    parser.add_argument("--out", required=True, help="Output .pvvep binary path")
    parser.add_argument("--shards-dir", default=None, help="Optional PVVSHD01 shard dir for 3-regime parity verification")
    parser.add_argument("--val-fold", type=int, default=1, help="Fold used to sample parity cases")
    parser.add_argument("--out-meta-json", default=None, help="Optional metadata JSON path")
    parser.add_argument("--out-golden-json", default=None, help="Optional golden parity JSON path")
    parser.add_argument("--use-raw-weights", action="store_true", help="Export raw weights instead of EMA shadows")
    parser.add_argument("--parity-tol", type=float, default=1.0e-4, help="Max allowed |Delta| between PyTorch and NumPy")
    parser.add_argument(
        "--model-license",
        default="CC-BY-NC-4.0",
        help="SPDX license identifier stamped into exported metadata JSON (default: CC-BY-NC-4.0)",
    )
    args = parser.parse_args()

    verify_samples: list[CompactSampleRecord] = []
    if args.shards_dir is not None:
        from .dataset import PvvshdCorpus

        first_cfg, _ = load_checkpoint_weights_for_export(args.checkpoints[0], use_raw_weights=args.use_raw_weights)
        gcfg = DualGraphConfig.for_k(
            k_neighbors=int(first_cfg["k_neighbors"]),
            num_rbf=int(first_cfg["num_rbf"]),
            max_rel_pos=int(first_cfg["max_rel_pos"]),
        )
        with PvvshdCorpus(args.shards_dir, folds={args.val_fold}) as corpus:
            # Find first bimodal protein (short <= 256 if available) and test all 3 regimes
            chosen = None
            s = None
            for i in range(min(len(corpus), 256)):
                s = corpus[i]
                if s.coord_n_ca_c_o_f32 is not None and s.deep_aa_target_f16 is not None:
                    if int(s.record["seq_len"]) <= 256:
                        chosen = s
                        break
                    if chosen is None:
                        chosen = s
            if chosen is not None:
                for reg in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY, ModalityRegime.MSA_ONLY):
                    verify_samples.append(
                        build_compact_sample_numpy(
                            chosen,
                            is_training=False,
                            forced_regime=reg,
                            graph_cfg=gcfg,
                        )
                    )
            del chosen, s

    meta = export_pvvep_binary(
        checkpoints=args.checkpoints,
        out_path=args.out,
        use_raw_weights=args.use_raw_weights,
        verify_samples=verify_samples or None,
        out_golden_json=args.out_golden_json,
        out_meta_json=args.out_meta_json,
        parity_tol=args.parity_tol,
        model_license=args.model_license,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    _cli()
