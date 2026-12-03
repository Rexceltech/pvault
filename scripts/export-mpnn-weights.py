#!/usr/bin/env python3
"""Zero-PyTorch converter from official MIT ProteinMPNN/SolubleMPNN/MembraneMPNN .pt checkpoints to PVMPNN01.

Uses ONLY Python stdlib + NumPy to safely parse the PyTorch ZIP/pickle storage directly
(zero `import torch` required, restricted safe Unpickler rejecting arbitrary globals),
validates all tensor shapes, dtypes, and finiteness, and writes a 64-byte-aligned PVMPNN01
binary sidecar with dual Castagnoli CRC-32C checksums (`header_crc32c` + payload `crc32c`)
via atomic `.tmp` staging and `os.replace`.

Supported upstream MIT checkpoints:
  - `dauparas/ProteinMPNN` (MIT License):
      * `v_48_020.pt` (`--model-kind proteinmpnn`)
      * `v_48_002.pt` (`--model-kind proteinmpnn`)
      * `soluble_v_48_020.pt` (`--model-kind solublempnn`)
  - `dauparas/LigandMPNN` (MIT License):
      * `per_residue_label_membrane_mpnn_v_48_020.pt` (`--model-kind membranempnn`)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import pickle
import struct
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import array
import math

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # Pure-stdlib fallback using array('f') + math.isfinite

PVMPNN_MAGIC = b"PVMPNN01"
PVMPNN_VERSION = 2
PVMPNN_ALIGN = 64
PVMPNN_HEADER_BYTES = 64
DTYPE_F32 = 1

MODEL_KIND_MAP = {
    "proteinmpnn": 1,
    "solublempnn": 2,
    "membranempnn": 4,
}
MEMBRANE_NUM_CLASSES = 3


def _build_crc32c_table() -> list[int]:
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
        table.append(crc)
    return table


_CRC32C_TABLE = _build_crc32c_table()


def crc32c_castagnoli(data: bytes | bytearray | memoryview) -> int:
    """Computes RFC 3720 Castagnoli CRC-32C (0x82F63B78)."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = (crc >> 8) ^ table[(crc ^ b) & 0xFF]
    return crc ^ 0xFFFFFFFF


class _StorageRef:
    __slots__ = ("storage_type", "key", "location", "size")

    def __init__(self, storage_type: str, key: str, location: str, size: int) -> None:
        self.storage_type = storage_type
        self.key = key
        self.location = location
        self.size = size


class _TensorRef:
    __slots__ = ("storage", "offset", "shape", "stride")

    def __init__(
        self,
        storage: _StorageRef,
        offset: int,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
    ) -> None:
        self.storage = storage
        self.offset = offset
        self.shape = tuple(int(d) for d in shape)
        self.stride = tuple(int(s) for s in stride)


def _rebuild_tensor_v2(
    storage: _StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: Any,
    metadata: Any = None,
) -> _TensorRef:
    return _TensorRef(storage, int(storage_offset), size, stride)


def _storage_type_tag(name: str) -> Any:
    class _Tag:
        storage_name = name

    return _Tag


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Safe restricted Unpickler permitting only PyTorch tensor/OrderedDict metadata."""

    _ALLOWED_STORAGES = {
        "FloatStorage",
        "DoubleStorage",
        "HalfStorage",
        "BFloat16Storage",
        "LongStorage",
        "IntStorage",
        "ByteStorage",
    }

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in self._ALLOWED_STORAGES:
            return _storage_type_tag(name)
        raise ValueError(f"Disallowed pickle global: {module}.{name}")

    def persistent_load(self, pid: Any) -> _StorageRef:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise ValueError(f"Unexpected persistent_load payload: {pid!r}")
        _, storage_cls, key, location, size = pid[:5]
        storage_name = getattr(storage_cls, "storage_name", str(storage_cls))
        return _StorageRef(storage_name, str(key), str(location), int(size))


def _load_float32_tensor(
    raw_bytes: bytes, offset: int, shape: tuple[int, ...], key: str
) -> tuple[tuple[int, ...], bytes]:
    elem_count = 1
    for dim in shape:
        elem_count *= dim
    byte_start = offset * 4
    byte_end = byte_start + elem_count * 4
    if offset < 0 or byte_end > len(raw_bytes):
        raise ValueError(f"Tensor {key!r} slice out of storage bounds")
    slice_bytes = raw_bytes[byte_start:byte_end]
    if np is not None:
        arr = np.frombuffer(slice_bytes, dtype="<f4")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor {key!r} contains NaN or Inf values")
    else:
        vals = array.array("f")
        vals.frombytes(slice_bytes)
        if sys.byteorder != "little":
            vals.byteswap()
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Tensor {key!r} contains NaN or Inf values")
    return shape, bytes(slice_bytes)


def load_pt_state_dict_no_torch(
    pt_path: Path,
) -> tuple[dict[str, Any], OrderedDict[str, tuple[tuple[int, ...], bytes]]]:
    """Loads a PyTorch ZIP checkpoint's model_state_dict as (shape, le_f32_bytes) without PyTorch."""
    with zipfile.ZipFile(pt_path, "r") as zf:
        names = zf.namelist()
        pkl_candidates = [n for n in names if n.endswith("data.pkl")]
        if len(pkl_candidates) != 1:
            raise ValueError(f"Expected 1 data.pkl in {pt_path}, found {pkl_candidates}")
        pkl_name = pkl_candidates[0]
        prefix = pkl_name[: -len("data.pkl")]

        obj = _RestrictedTorchUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if not isinstance(obj, dict) or "model_state_dict" not in obj:
            raise ValueError(f"Checkpoint {pt_path} missing top-level 'model_state_dict'")

        raw_sd = obj["model_state_dict"]
        tensors: OrderedDict[str, tuple[tuple[int, ...], bytes]] = OrderedDict()
        for key, tref in raw_sd.items():
            if not isinstance(tref, _TensorRef):
                raise ValueError(f"State dict entry {key!r} is not a tensor reference")
            if tref.storage.storage_type != "FloatStorage":
                raise ValueError(
                    f"Tensor {key!r} has storage {tref.storage.storage_type}, expected FloatStorage"
                )
            data_member = f"{prefix}data/{tref.storage.key}"
            raw_bytes = zf.read(data_member)
            # Verify standard C-contiguous stride
            expected_stride = []
            acc = 1
            for dim in reversed(tref.shape):
                expected_stride.append(acc)
                acc *= dim
            expected_stride.reverse()
            if tuple(expected_stride) != tref.stride:
                raise ValueError(
                    f"Tensor {key!r} has non-contiguous stride {tref.stride}, expected {tuple(expected_stride)}"
                )
            tensors[key] = _load_float32_tensor(raw_bytes, tref.offset, tref.shape, key)

        meta = {k: v for k, v in obj.items() if k != "model_state_dict"}
        return meta, tensors


def canonical_tensor_specs(
    hidden_dim: int,
    pos_emb_dim: int,
    num_enc_layers: int,
    num_dec_layers: int,
    num_rbf: int,
    max_rel_pos: int,
    vocab_size: int,
    model_kind: int = MODEL_KIND_MAP["proteinmpnn"],
) -> list[tuple[str, tuple[int, ...]]]:
    d = hidden_dim
    buckets = 2 * max_rel_pos + 2
    edge_in = pos_emb_dim + 25 * num_rbf
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("features.embeddings.linear.weight", (pos_emb_dim, buckets)),
        ("features.embeddings.linear.bias", (pos_emb_dim,)),
        ("features.edge_embedding.weight", (d, edge_in)),
        ("features.norm_edges.weight", (d,)),
        ("features.norm_edges.bias", (d,)),
        ("W_e.weight", (d, d)),
        ("W_e.bias", (d,)),
        ("W_s.weight", (vocab_size, d)),
    ]
    for i in range(num_enc_layers):
        p = f"encoder_layers.{i}"
        specs.extend(
            [
                (f"{p}.norm1.weight", (d,)),
                (f"{p}.norm1.bias", (d,)),
                (f"{p}.norm2.weight", (d,)),
                (f"{p}.norm2.bias", (d,)),
                (f"{p}.norm3.weight", (d,)),
                (f"{p}.norm3.bias", (d,)),
                (f"{p}.W1.weight", (d, 3 * d)),
                (f"{p}.W1.bias", (d,)),
                (f"{p}.W2.weight", (d, d)),
                (f"{p}.W2.bias", (d,)),
                (f"{p}.W3.weight", (d, d)),
                (f"{p}.W3.bias", (d,)),
                (f"{p}.W11.weight", (d, 3 * d)),
                (f"{p}.W11.bias", (d,)),
                (f"{p}.W12.weight", (d, d)),
                (f"{p}.W12.bias", (d,)),
                (f"{p}.W13.weight", (d, d)),
                (f"{p}.W13.bias", (d,)),
                (f"{p}.dense.W_in.weight", (4 * d, d)),
                (f"{p}.dense.W_in.bias", (4 * d,)),
                (f"{p}.dense.W_out.weight", (d, 4 * d)),
                (f"{p}.dense.W_out.bias", (d,)),
            ]
        )
    for i in range(num_dec_layers):
        p = f"decoder_layers.{i}"
        specs.extend(
            [
                (f"{p}.norm1.weight", (d,)),
                (f"{p}.norm1.bias", (d,)),
                (f"{p}.norm2.weight", (d,)),
                (f"{p}.norm2.bias", (d,)),
                (f"{p}.W1.weight", (d, 4 * d)),
                (f"{p}.W1.bias", (d,)),
                (f"{p}.W2.weight", (d, d)),
                (f"{p}.W2.bias", (d,)),
                (f"{p}.W3.weight", (d, d)),
                (f"{p}.W3.bias", (d,)),
                (f"{p}.dense.W_in.weight", (4 * d, d)),
                (f"{p}.dense.W_in.bias", (4 * d,)),
                (f"{p}.dense.W_out.weight", (d, 4 * d)),
                (f"{p}.dense.W_out.bias", (d,)),
            ]
        )
    specs.extend(
        [
            ("W_out.weight", (vocab_size, d)),
            ("W_out.bias", (vocab_size,)),
        ]
    )
    if model_kind == MODEL_KIND_MAP["membranempnn"]:
        specs.extend(
            [
                ("features.node_embedding.weight", (d, MEMBRANE_NUM_CLASSES)),
                ("features.norm_nodes.weight", (d,)),
                ("features.norm_nodes.bias", (d,)),
                ("W_v.weight", (d, d)),
                ("W_v.bias", (d,)),
            ]
        )
    return specs


def infer_config(
    meta: dict[str, Any], tensors: OrderedDict[str, tuple[tuple[int, ...], bytes]]
) -> dict[str, int]:
    pos_shape = tensors["features.embeddings.linear.weight"][0]
    edge_shape = tensors["features.edge_embedding.weight"][0]
    ws_shape = tensors["W_s.weight"][0]

    pos_emb_dim, pos_buckets = pos_shape
    if (pos_buckets - 2) % 2 != 0:
        raise ValueError(f"Invalid positional bucket count: {pos_buckets}")
    max_rel_pos = (pos_buckets - 2) // 2

    hidden_dim, edge_in = edge_shape
    if (edge_in - pos_emb_dim) % 25 != 0:
        raise ValueError(f"Invalid edge_in={edge_in} for pos_emb_dim={pos_emb_dim}")
    num_rbf = (edge_in - pos_emb_dim) // 25

    vocab_size, ws_d = ws_shape
    if ws_d != hidden_dim:
        raise ValueError(f"W_s hidden_dim mismatch: {ws_d} vs {hidden_dim}")

    enc_indices = {
        int(k.split(".")[1]) for k in tensors if k.startswith("encoder_layers.")
    }
    dec_indices = {
        int(k.split(".")[1]) for k in tensors if k.startswith("decoder_layers.")
    }
    num_enc_layers = max(enc_indices) + 1
    num_dec_layers = max(dec_indices) + 1
    k_neighbors = int(meta.get("num_edges", 48))

    return {
        "hidden_dim": int(hidden_dim),
        "pos_emb_dim": int(pos_emb_dim),
        "num_enc_layers": int(num_enc_layers),
        "num_dec_layers": int(num_dec_layers),
        "k_neighbors": k_neighbors,
        "num_rbf": int(num_rbf),
        "max_rel_pos": int(max_rel_pos),
        "vocab_size": int(vocab_size),
    }


def align_up_64(n: int) -> int:
    return (n + PVMPNN_ALIGN - 1) & ~(PVMPNN_ALIGN - 1)


def pack_linear_panels(raw: bytes, out_dim: int, in_dim: int) -> bytes:
    """Packs row-major [out_dim, in_dim] f32 bytes into [out_dim/16][in_dim][16] + [out_dim%16][in_dim]."""
    n_panels = out_dim // 16
    n_full = n_panels * 16
    if n_panels == 0:
        return raw
    if np is not None:
        arr = np.frombuffer(raw, dtype="<f4").reshape(out_dim, in_dim)
        panels = np.ascontiguousarray(
            arr[:n_full].reshape(n_panels, 16, in_dim).transpose(0, 2, 1)
        )
        tail = np.ascontiguousarray(arr[n_full:])
        return panels.tobytes() + tail.tobytes()

    vals = array.array("f")
    vals.frombytes(raw)
    if sys.byteorder != "little":
        vals.byteswap()
    packed = array.array("f")
    for p in range(n_panels):
        row_base = p * 16
        for k in range(in_dim):
            for lane in range(16):
                packed.append(vals[(row_base + lane) * in_dim + k])
    packed.extend(vals[n_full * in_dim :])
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def pack_pvmpnn01(
    cfg: dict[str, int],
    model_kind: int,
    tensors: OrderedDict[str, tuple[tuple[int, ...], bytes]],
    attribution: str,
) -> bytes:
    specs = canonical_tensor_specs(
        hidden_dim=cfg["hidden_dim"],
        pos_emb_dim=cfg["pos_emb_dim"],
        num_enc_layers=cfg["num_enc_layers"],
        num_dec_layers=cfg["num_dec_layers"],
        num_rbf=cfg["num_rbf"],
        max_rel_pos=cfg["max_rel_pos"],
        vocab_size=cfg["vocab_size"],
        model_kind=model_kind,
    )
    expected_keys = [k for k, _ in specs]
    if set(tensors.keys()) != set(expected_keys):
        missing = sorted(set(expected_keys) - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - set(expected_keys))
        raise ValueError(f"Tensor key mismatch: missing={missing}, extra={extra}")

    payload = bytearray()
    for name, expected_shape in specs:
        shape, raw = tensors[name]
        if shape != expected_shape:
            raise ValueError(
                f"Tensor {name!r} shape mismatch: got {shape}, expected {expected_shape}"
            )
        expected_nbytes = 4
        for dim in expected_shape:
            expected_nbytes *= dim
        if len(raw) != expected_nbytes:
            raise ValueError(
                f"Tensor {name!r} byte length mismatch: got {len(raw)}, expected {expected_nbytes}"
            )
        if len(expected_shape) == 2 and name != "W_s.weight":
            raw = pack_linear_panels(raw, expected_shape[0], expected_shape[1])
        payload.extend(raw)
        pad = align_up_64(len(raw)) - len(raw)
        if pad:
            payload.extend(b"\x00" * pad)

    attribution_offset = PVMPNN_HEADER_BYTES + len(payload)
    attr_bytes = attribution.encode("utf-8")
    if not attr_bytes.strip():
        raise ValueError("Attribution string must be non-empty")
    payload.extend(attr_bytes)
    attr_pad = align_up_64(len(attr_bytes)) - len(attr_bytes)
    if attr_pad:
        payload.extend(b"\x00" * attr_pad)

    payload_crc = crc32c_castagnoli(payload)
    # RawMpnnHeader layout (64 bytes, little-endian, zero implicit padding):
    # 8s I B B B B H H H H H H H H Q I I I I 8s
    hdr_fmt = "<8sIBBBBHHHHHHHHQIIII8s"
    assert struct.calcsize(hdr_fmt) == PVMPNN_HEADER_BYTES

    hdr_zero_crc = struct.pack(
        hdr_fmt,
        PVMPNN_MAGIC,
        PVMPNN_VERSION,
        model_kind,
        DTYPE_F32,
        cfg["num_enc_layers"],
        cfg["num_dec_layers"],
        cfg["hidden_dim"],
        cfg["k_neighbors"],
        cfg["num_rbf"],
        cfg["max_rel_pos"],
        cfg["vocab_size"],
        len(specs),
        cfg["pos_emb_dim"],
        0,  # reserved0
        len(payload),
        payload_crc,
        attribution_offset,
        len(attr_bytes),
        0,  # header_crc32c placeholder
        b"\x00" * 8,  # reserved1
    )
    header_crc = crc32c_castagnoli(hdr_zero_crc)
    header = struct.pack(
        hdr_fmt,
        PVMPNN_MAGIC,
        PVMPNN_VERSION,
        model_kind,
        DTYPE_F32,
        cfg["num_enc_layers"],
        cfg["num_dec_layers"],
        cfg["hidden_dim"],
        cfg["k_neighbors"],
        cfg["num_rbf"],
        cfg["max_rel_pos"],
        cfg["vocab_size"],
        len(specs),
        cfg["pos_emb_dim"],
        0,
        len(payload),
        payload_crc,
        attribution_offset,
        len(attr_bytes),
        header_crc,
        b"\x00" * 8,
    )
    return header + bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert official MIT ProteinMPNN/SolubleMPNN/MembraneMPNN .pt checkpoints "
            "to PVMPNN01 without PyTorch."
        ),
        epilog=(
            "Supported upstream MIT checkpoints:\n"
            "  dauparas/ProteinMPNN (MIT):\n"
            "    - v_48_020.pt (--model-kind proteinmpnn)\n"
            "    - v_48_002.pt (--model-kind proteinmpnn)\n"
            "    - soluble_v_48_020.pt (--model-kind solublempnn)\n"
            "  dauparas/LigandMPNN (MIT):\n"
            "    - per_residue_label_membrane_mpnn_v_48_020.pt (--model-kind membranempnn)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_pt", type=Path, help="Path to source .pt checkpoint")
    parser.add_argument("output_pvmpnn", type=Path, help="Path to output .pvmpnn file")
    parser.add_argument(
        "--model-kind",
        choices=sorted(MODEL_KIND_MAP.keys()),
        required=True,
        help="Model family discriminant",
    )
    parser.add_argument(
        "--attribution",
        default=None,
        help="Optional custom UTF-8 license attribution string",
    )
    args = parser.parse_args()

    # Verify RFC 3720 CRC-32C self-check before writing any file.
    if crc32c_castagnoli(b"123456789") != 0xE3069283:
        raise RuntimeError("Internal CRC-32C self-check failed")

    src_sha256 = hashlib.sha256(args.input_pt.read_bytes()).hexdigest()
    meta, tensors = load_pt_state_dict_no_torch(args.input_pt)
    cfg = infer_config(meta, tensors)

    if args.attribution:
        attribution = args.attribution
    elif args.model_kind == "membranempnn":
        attribution = (
            f"MembraneMPNN weights ({args.input_pt.name}, sha256={src_sha256}); "
            "Dauparas et al. (2025) Nature Methods 22:1110-1116 (LigandMPNN / MembraneMPNN); "
            "MIT License, Copyright (c) 2023 Justas Dauparas (dauparas/LigandMPNN)."
        )
    else:
        attribution = (
            f"ProteinMPNN weights ({args.input_pt.name}, sha256={src_sha256}); "
            "Dauparas et al. (2022) Science 378:49-56; "
            "MIT License, Copyright (c) 2022 Justas Dauparas (dauparas/ProteinMPNN)."
        )
    blob = pack_pvmpnn01(cfg, MODEL_KIND_MAP[args.model_kind], tensors, attribution)

    args.output_pvmpnn.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.output_pvmpnn.with_name(f".tmp_{args.output_pvmpnn.name}.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, args.output_pvmpnn)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print(
        f"Wrote {args.output_pvmpnn} ({len(blob):,} bytes, kind={args.model_kind}, "
        f"d={cfg['hidden_dim']}, k={cfg['k_neighbors']}, enc={cfg['num_enc_layers']}, "
        f"dec={cfg['num_dec_layers']}, tensors={len(tensors)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
