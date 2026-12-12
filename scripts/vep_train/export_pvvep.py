# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy 64B-aligned PVVEP01 & PVVEP02 multi-member BLIS binary exporter, mmap reader,
pure-NumPy reference verifier, and Rust golden parity fixture generator.

Module top-level imports strictly avoid PyTorch so `MmapPvvepModel`, `MmapPvvep02Model`,
`numpy_infer_pvvep`, `numpy_infer_pvvep02_struct3d`, and `numpy_infer_pvvep02_evo` run
as standalone zero-PyTorch reference verifiers.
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
    MAX_PARTNER_RESIDUES,
    ModalityRegime,
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS,
    NUM_PHYLO_SHELLS_V4,
    PVVEP02_ALIGN,
    PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_EVO_CTMC_K,
    PVVEP02_DEFAULT_FUSION_CONS_LAMBDA,
    PVVEP02_DEFAULT_FUSION_GEMME_ALPHA,
    PVVEP02_DEFAULT_FUSION_WEIGHT,
    PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
    PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_JS_SHRINK_K,
    PVVEP02_DEFAULT_NEFF_RAMP_K,
    PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    PVVEP02_DEFAULT_PARTNER_K_NEIGHBORS,
    PVVEP02_DEFAULT_PSSM_BLOSUM_K,
    PVVEP02_DEFAULT_PSSM_SKIP_EPS,
    PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_RMS_EPS,
    PVVEP02_DEFAULT_RMS_MIN_SCALE,
    PVVEP02_ENSEMBLE_MEAN_POTTS,
    PVVEP02_EVO_NODE_IN_DIM,
    PVVEP02_EVO_NODE_IN_DIM_V3,
    PVVEP02_EVO_SKIP_GATE_IN_DIM,
    PVVEP02_FLAG_EVO_USE_CLADE_SKIP,
    PVVEP02_FLAG_EVO_USE_CTMC_PRIOR,
    PVVEP02_FLAG_EVO_USE_GEMME_WTFREE,
    PVVEP02_FLAG_EVO_USE_JS_SHRINK,
    PVVEP02_FLAG_EVO_USE_LOW_RANK_J,
    PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM,
    PVVEP02_FLAG_EVO_USE_PSSM_SKIP,
    PVVEP02_FLAG_HAS_EVO,
    PVVEP02_FLAG_HAS_STRUCT3D,
    PVVEP02_FUSION_C3D_GATED_ADDITIVE,
    PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS,
    PVVEP02_FUSION_GLOBAL,
    PVVEP02_FUSION_PER_RESIDUE_CONVEX,
    PVVEP02_HEADER_BYTES,
    PVVEP02_HEADER_RESERVED_BYTES,
    PVVEP02_KNOWN_FLAGS_MASK,
    PVVEP02_MAGIC,
    PVVEP02_MAX_MEMBERS,
    PVVEP02_STRUCT3D_NODE_IN_DIM,
    PVVEP02_VERSION,
    PVVEP02_WEIGHT_DTYPE_FP32_BLIS,
    PVVEP05_ALIGN,
    PVVEP05_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP05_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP05_DEFAULT_BOLTZ_WT_GAMMA0,
    PVVEP05_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP05_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP05_DEFAULT_CTMC_K,
    PVVEP05_DEFAULT_FUSION_AFDB_PACK_K,
    PVVEP05_DEFAULT_FUSION_CONS_LAMBDA,
    PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX,
    PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
    PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID,
    PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR,
    PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA,
    PVVEP05_DEFAULT_FUSION_WEIGHT,
    PVVEP05_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP05_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP05_DEFAULT_HOPFIELD_RANK,
    PVVEP05_DEFAULT_INDEL_MODE,
    PVVEP05_DEFAULT_INDEL_MODE_UNIFIED_MDI,
    PVVEP05_DEFAULT_INDEL_REG_BETA,
    PVVEP05_DEFAULT_INDEL_REG_HALF_WIN,
    PVVEP05_DEFAULT_J_LOW_RANK,
    PVVEP05_DEFAULT_JS_SHRINK_K,
    PVVEP05_DEFAULT_NEFF_RAMP_K,
    PVVEP05_DEFAULT_PSSM_SKIP_EPS,
    PVVEP05_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP05_DEFAULT_PSSM_SKIP_MAX_SCALE,
    PVVEP05_DEFAULT_RMS_EPS,
    PVVEP05_DEFAULT_RMS_MIN_SCALE,
    PVVEP05_ENSEMBLE_MEAN_POTTS,
    PVVEP05_EVO_NODE_IN_DIM,
    PVVEP05_EVO_SKIP_GATE_IN_DIM,
    PVVEP05_FLAG_EVO_USE_GAUSS_DCA_SKIP,
    PVVEP05_FLAG_HAS_EVO,
    PVVEP05_FLAG_HAS_STRUCT3D,
    PVVEP05_HEADER_BYTES,
    PVVEP05_HEADER_RESERVED_BYTES,
    PVVEP05_INDEL_MODE_HYBRID_S2,
    PVVEP05_INDEL_MODE_PURE_POTTS,
    PVVEP05_INDEL_MODE_UNIFIED_MDI,
    PVVEP05_KNOWN_FLAGS_MASK,
    PVVEP05_MAGIC,
    PVVEP05_MAX_FILE_BYTES,
    PVVEP05_MAX_MEMBERS,
    PVVEP05_STRUCT3D_BASE_NODE_DIM,
    PVVEP05_STRUCT3D_GNM_DIM,
    PVVEP05_STRUCT3D_NODE_IN_DIM,
    PVVEP05_UNIFIED_MDI_PROB_EPS,
    PVVEP05_VERSION,
    PVVEP05_WEIGHT_DTYPE_FP32_BLIS,
    PVVEP_ALIGN,
    PVVEP_DEFAULT_LN_EPS,
    PVVEP_ENSEMBLE_MEAN_POTTS,
    PVVEP_HEADER_BYTES,
    PVVEP_MAGIC,
    PVVEP_MAX_MEMBERS,
    PVVEP_VERSION,
    StructureModality,
    VEP_NODE_IN_DIM,
    VEP_NUM_INDEL_CHANNELS,
    VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
    compute_pvvep02_evo_edge_in_dim,
    compute_pvvep02_struct3d_edge_in_dim,
    compute_pvvep05_evo_edge_in_dim,
    compute_pvvep05_struct3d_edge_in_dim,
    compute_vep_edge_in_dim,
    compute_yang_gamma4_rates_numpy,
    crc32c,
    encode_struct3d_v3_gnm_block_numpy,
)
from .features import (
    CompactSampleRecord,
    DualGraphConfig,
    _FRAME_EPS,
    _PAIR_25_DST_NP,
    _PAIR_25_SRC_NP,
    _dihedral_sin_cos_numpy,
    build_compact_sample_numpy,
    compute_geom_features_numpy,
)

# Exact 256-byte #[repr(C)] naturally aligned PVVEP01 header (zero implicit padding).
_PVVEP_HEADER_STRUCT = struct.Struct("<8sIIQQQII32s12I3f2I108s")
assert _PVVEP_HEADER_STRUCT.size == PVVEP_HEADER_BYTES
_ZERO_RESERVED_108 = b"\x00" * 108

# Exact 512-byte #[repr(C, align(64))] naturally aligned PVVEP02 header (zero implicit padding):
#   [0..8)     magic: [u8; 8] = b"PVVEP02\x00"
#   [8..12)    version: u32 = 2
#   [12..16)   flags: u32 (bit0=HAS_STRUCT3D, bit1=HAS_EVO, bit2=EVO_USE_PSSM_SKIP,
#                          bit3=EVO_USE_CLADE_SKIP, bit4=EVO_USE_PSSM_BLOSUM, bit5=EVO_USE_JS_SHRINK)
#   [16..24)   payload_offset: u64 = 512
#   [24..32)   payload_bytes: u64
#   [32..40)   s3d_payload_offset: u64 (file-relative, 64B-aligned; 0 if num_members_3d == 0)
#   [40..48)   s3d_member_stride_bytes: u64 (64B-aligned; 0 if num_members_3d == 0)
#   [48..56)   evo_payload_offset: u64 (file-relative, 64B-aligned; 0 if num_members_evo == 0)
#   [56..64)   evo_member_stride_bytes: u64 (64B-aligned; 0 if num_members_evo == 0)
#   [64..68)   payload_crc32c: u32 (CRC-32C over [512..512+payload_bytes))
#   [68..72)   header_crc32c: u32 (CRC-32C over [0..68) || [72..512))
#   [72..104)  payload_sha256: [u8; 32]
#   [104..184) Struct3dTowerV2 block (16*u32 + 4*f32 = 80 B)
#   [184..252) EvoTowerV2 block (13*u32 + 4*f32 = 68 B)
#   [252..280) Fusion & Metadata block (3*u32 + 4*f32 = 28 B)
#   [280..288) EvoTowerV2.1 extension block (2*f32 = 8 B: evo_pssm_blosum_k, evo_js_shrink_k)
#   [288..308) EvoTowerV3.0 extension block (f32, u32, f32, u32, f32 = 20 B:
#              evo_ctmc_k, evo_gemme_skip_hidden, evo_gemme_skip_max_scale,
#              evo_j_low_rank, fusion_cons_lambda; all zero-when-unset fail-closed)
#   [308..312) EvoTowerV3.1 extension block (f32 = 4 B: fusion_gemme_alpha in [0.0, 1.0])
#   [312..512) reserved: [u8; 200] (all zeros)
_PVVEP02_HEADER_STRUCT = struct.Struct("<8sIIQQQQQQII32s16I4f13I4f3I4f2ffIfIff200s")
assert _PVVEP02_HEADER_STRUCT.size == PVVEP02_HEADER_BYTES
assert struct.calcsize("<8sIIQQQQQQI") == 68
assert struct.calcsize("<8sIIQQQQQQII") == 72
assert struct.calcsize("<8sIIQQQQQQII32s") == 104
assert struct.calcsize("<8sIIQQQQQQII32s16I4f") == 184
assert struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f") == 252
assert struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f3I4f") == 280
assert struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f3I4f2f") == 288
assert struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f3I4f2ffIfIf") == 308
assert struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f3I4f2ffIfIff") == 312
_ZERO_RESERVED_200 = b"\x00" * PVVEP02_HEADER_RESERVED_BYTES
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
    """Single tensor entry inside a 64B-aligned PVVEP01/PVVEP02 member payload."""

    name: str
    numel: int
    packed_linear_shape: tuple[int, int] | None = None  # (out_dim, in_dim) if PackedWeights
    raw_shape: tuple[int, ...] = ()


def _lin_specs(name: str, out_d: int, in_d: int, has_bias: bool = True) -> list[TensorSpec]:
    res = [TensorSpec(f"{name}.weight", out_d * in_d, packed_linear_shape=(out_d, in_d))]
    if has_bias:
        res.append(TensorSpec(f"{name}.bias", out_d, raw_shape=(out_d,)))
    return res


def _ln_specs(name: str, width: int) -> list[TensorSpec]:
    return [
        TensorSpec(f"{name}.weight", width, raw_shape=(width,)),
        TensorSpec(f"{name}.bias", width, raw_shape=(width,)),
    ]


def _mpnn_layer_specs(prefix: str, d: int, m: int, ffn: int, gb: int) -> list[TensorSpec]:
    specs: list[TensorSpec] = []
    specs.extend(_ln_specs(f"{prefix}.norm_node", d))
    specs.extend(_ln_specs(f"{prefix}.norm_edge", d))
    specs.extend(_lin_specs(f"{prefix}.w1_self", m, d, True))
    specs.extend(_lin_specs(f"{prefix}.w1_nbr", m, d, False))
    specs.extend(_lin_specs(f"{prefix}.w1_edge", m, d, False))
    specs.extend(_lin_specs(f"{prefix}.w2", m, m, True))
    specs.extend(_lin_specs(f"{prefix}.w3", d, m, True))
    specs.extend(_lin_specs(f"{prefix}.w_gate", d, m, True))
    specs.extend(_lin_specs(f"{prefix}.global_ctx.fc1", gb, d * 2, True))
    specs.extend(_ln_specs(f"{prefix}.global_ctx.ln", gb))
    specs.extend(_lin_specs(f"{prefix}.global_ctx.fc2", d * 2, gb, True))
    specs.extend(_ln_specs(f"{prefix}.norm_ffn", d))
    specs.extend(_lin_specs(f"{prefix}.ffn1", ffn, d, True))
    specs.extend(_lin_specs(f"{prefix}.ffn2", d, ffn, True))
    specs.extend(_ln_specs(f"{prefix}.norm_edge_node", d))
    specs.extend(_lin_specs(f"{prefix}.e1_self", m, d, True))
    specs.extend(_lin_specs(f"{prefix}.e1_nbr", m, d, False))
    specs.extend(_lin_specs(f"{prefix}.e1_edge", m, d, False))
    specs.extend(_lin_specs(f"{prefix}.e2", d, m, True))
    return specs


def _specs_stride_bytes(specs: tuple[TensorSpec, ...]) -> int:
    total = 0
    for spec in specs:
        total += align64(spec.numel * 4)
    return total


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

    specs: list[TensorSpec] = []
    specs.extend(_lin_specs("node_proj", d, node_in_dim, True))
    specs.append(TensorSpec("modality_emb.weight", 3 * d, raw_shape=(3, d)))
    specs.extend(_ln_specs("node_ln", d))
    specs.extend(_lin_specs("edge_proj", d, edge_in_dim, True))
    specs.extend(_ln_specs("edge_ln", d))

    for l in range(num_layers):
        specs.extend(_mpnn_layer_specs(f"layers.{l}", d, m, ffn, gb))

    specs.extend(_ln_specs("out_node_ln", d))
    specs.extend(_ln_specs("out_edge_ln", d))
    specs.extend(_lin_specs("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(_lin_specs("head_j1", jh, d, True))
    specs.extend(_lin_specs("head_j2", NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, True))
    specs.extend(_lin_specs("head_indel", VEP_NUM_INDEL_CHANNELS, d, True))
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
    return _specs_stride_bytes(
        _tensor_specs_for_vep(
            hidden_dim=hidden_dim,
            msg_dim=msg_dim,
            ffn_dim=ffn_dim,
            j_head_hidden=j_head_hidden,
            global_ctx_bottleneck=global_ctx_bottleneck,
            num_layers=num_layers,
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
        )
    )


def _tensor_specs_for_pvvep02_struct3d(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int = PVVEP02_STRUCT3D_NODE_IN_DIM,
    edge_in_dim: int = compute_pvvep02_struct3d_edge_in_dim(),
) -> tuple[TensorSpec, ...]:
    """Canonical ordered tensor specs for one inference-only `Struct3dTowerV2` member (strictly 0 aux heads)."""
    d = hidden_dim
    m = msg_dim
    ffn = ffn_dim
    jh = j_head_hidden
    gb = global_ctx_bottleneck

    specs: list[TensorSpec] = []
    specs.extend(_lin_specs("node_proj", d, node_in_dim, True))
    specs.extend(_ln_specs("node_ln", d))
    specs.extend(_lin_specs("edge_proj", d, edge_in_dim, True))
    specs.extend(_ln_specs("edge_ln", d))

    for l in range(num_layers):
        specs.extend(_mpnn_layer_specs(f"layers.{l}", d, m, ffn, gb))

    specs.extend(_ln_specs("out_node_ln", d))
    specs.extend(_ln_specs("out_edge_ln", d))
    specs.extend(_lin_specs("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(_lin_specs("head_j1", jh, d, True))
    specs.extend(_lin_specs("head_j2", NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, True))
    specs.extend(_lin_specs("head_indel_hmm", NUM_INDEL_HMM_CHANNELS, d, True))
    specs.extend(_lin_specs("head_ins_aa", NUM_AA_CHANNELS, d, True))
    return tuple(specs)


def _tensor_specs_for_pvvep02_evo(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int = PVVEP02_EVO_NODE_IN_DIM,
    edge_in_dim: int = compute_pvvep02_evo_edge_in_dim(),
    use_pssm_skip: bool = False,
    pssm_skip_hidden: int = PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
    use_pssm_blosum: bool = False,
    use_ctmc_prior: bool = False,
    use_clade_skip: bool = False,
    clade_skip_hidden: int = PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN,
    use_gemme_wtfree: bool = False,
    gemme_skip_hidden: int = PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
    j_low_rank: int = 0,
) -> tuple[TensorSpec, ...]:
    """Canonical ordered tensor specs for one inference-only `EvoTowerV2/V3` member (Section 2.2 pinned cursor)."""
    if use_pssm_blosum and not use_pssm_skip:
        raise ValueError("PVVEP02 Evo tensor layout requires use_pssm_skip=True when use_pssm_blosum=True")
    if use_ctmc_prior and not use_pssm_skip:
        raise ValueError("PVVEP02 Evo tensor layout requires use_pssm_skip=True when use_ctmc_prior=True")
    if use_pssm_blosum and use_ctmc_prior:
        raise ValueError("PVVEP02 Evo tensor layout forbids both use_pssm_blosum and use_ctmc_prior")
    if j_low_rank < 0 or j_low_rank > NUM_AA_CHANNELS:
        raise ValueError(f"PVVEP02 Evo j_low_rank must be in 0..={NUM_AA_CHANNELS}, got {j_low_rank}")

    d = hidden_dim
    m = msg_dim
    ffn = ffn_dim
    jh = j_head_hidden
    gb = global_ctx_bottleneck

    # (1) Input projections, MPNN layers 0..L, head_h, head_j1
    specs: list[TensorSpec] = []
    specs.extend(_lin_specs("node_proj", d, node_in_dim, True))
    specs.extend(_ln_specs("node_ln", d))
    specs.extend(_lin_specs("edge_proj", d, edge_in_dim, True))
    specs.extend(_ln_specs("edge_ln", d))

    for l in range(num_layers):
        specs.extend(_mpnn_layer_specs(f"layers.{l}", d, m, ffn, gb))

    specs.extend(_ln_specs("out_node_ln", d))
    specs.extend(_ln_specs("out_edge_ln", d))
    specs.extend(_lin_specs("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(_lin_specs("head_j1", jh, d, True))

    # (2) Coupling projection slot (mid-slab): Dense head_j2 OR Low-Rank Bilinear
    if j_low_rank > 0:
        r = int(j_low_rank)
        sym_dim = (r * (r + 1)) // 2
        anti_dim = (r * (r - 1)) // 2
        specs.append(TensorSpec("j_u_dc", NUM_AA_CHANNELS * r, raw_shape=(NUM_AA_CHANNELS, r)))
        specs.extend(_lin_specs("head_c_sym", sym_dim, jh, True))
        if anti_dim > 0:
            specs.extend(_lin_specs("head_c_anti", anti_dim, jh, False))
    else:
        specs.extend(_lin_specs("head_j2", NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, True))

    # (3) Indel HMM and insertion AA heads
    specs.extend(_lin_specs("head_indel_hmm", NUM_INDEL_HMM_CHANNELS, d, True))
    specs.extend(_lin_specs("head_ins_aa", NUM_AA_CHANNELS, d, True))

    # (4) pssm_skip + prior slot (BLOSUM logits OR pre-eigendecomposed reversible CTMC)
    if use_pssm_skip:
        specs.append(TensorSpec("pssm_shell_logits", NUM_PHYLO_SHELLS, raw_shape=(NUM_PHYLO_SHELLS,)))
        specs.extend(_lin_specs("pssm_gate_fc1", pssm_skip_hidden, PVVEP02_EVO_SKIP_GATE_IN_DIM, True))
        specs.extend(_lin_specs("pssm_gate_fc2", 1, pssm_skip_hidden, True))
        if use_pssm_blosum:
            specs.append(
                TensorSpec(
                    "pssm_blosum_logits",
                    NUM_AA_CHANNELS * NUM_AA_CHANNELS,
                    raw_shape=(NUM_AA_CHANNELS, NUM_AA_CHANNELS),
                )
            )
        elif use_ctmc_prior:
            specs.append(
                TensorSpec(
                    "ctmc_v",
                    NUM_AA_CHANNELS * NUM_AA_CHANNELS,
                    raw_shape=(NUM_AA_CHANNELS, NUM_AA_CHANNELS),
                )
            )
            specs.append(TensorSpec("ctmc_lambda", NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS,)))
            specs.append(TensorSpec("ctmc_pi", NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS,)))

    # (5) clade_skip
    if use_clade_skip:
        specs.extend(_lin_specs("clade_gate_fc1", clade_skip_hidden, PVVEP02_EVO_SKIP_GATE_IN_DIM, True))
        specs.extend(_lin_specs("clade_gate_fc2", 2, clade_skip_hidden, True))

    # (6) gemme_skip tail slot (v3.0)
    if use_gemme_wtfree:
        specs.extend(_lin_specs("gemme_gate_fc1", gemme_skip_hidden, PVVEP02_EVO_SKIP_GATE_IN_DIM, True))
        specs.extend(_lin_specs("gemme_gate_fc2", 2, gemme_skip_hidden, True))

    return tuple(specs)


def compute_pvvep02_struct3d_member_stride_bytes(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int = PVVEP02_STRUCT3D_NODE_IN_DIM,
    edge_in_dim: int = compute_pvvep02_struct3d_edge_in_dim(),
) -> int:
    """Computes exact 64B-aligned byte stride for one PVVEP02 `Struct3dTowerV2` member."""
    return _specs_stride_bytes(
        _tensor_specs_for_pvvep02_struct3d(
            hidden_dim=hidden_dim,
            msg_dim=msg_dim,
            ffn_dim=ffn_dim,
            j_head_hidden=j_head_hidden,
            global_ctx_bottleneck=global_ctx_bottleneck,
            num_layers=num_layers,
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
        )
    )


def compute_pvvep02_evo_member_stride_bytes(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int = PVVEP02_EVO_NODE_IN_DIM,
    edge_in_dim: int = compute_pvvep02_evo_edge_in_dim(),
    use_pssm_skip: bool = False,
    pssm_skip_hidden: int = PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
    use_pssm_blosum: bool = False,
    use_ctmc_prior: bool = False,
    use_clade_skip: bool = False,
    clade_skip_hidden: int = PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN,
    use_gemme_wtfree: bool = False,
    gemme_skip_hidden: int = PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
    j_low_rank: int = 0,
) -> int:
    """Computes exact 64B-aligned byte stride for one PVVEP02 `EvoTowerV2/V3` member."""
    return _specs_stride_bytes(
        _tensor_specs_for_pvvep02_evo(
            hidden_dim=hidden_dim,
            msg_dim=msg_dim,
            ffn_dim=ffn_dim,
            j_head_hidden=j_head_hidden,
            global_ctx_bottleneck=global_ctx_bottleneck,
            num_layers=num_layers,
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            use_pssm_skip=use_pssm_skip,
            pssm_skip_hidden=pssm_skip_hidden,
            use_pssm_blosum=use_pssm_blosum,
            use_ctmc_prior=use_ctmc_prior,
            use_clade_skip=use_clade_skip,
            clade_skip_hidden=clade_skip_hidden,
            use_gemme_wtfree=use_gemme_wtfree,
            gemme_skip_hidden=gemme_skip_hidden,
            j_low_rank=j_low_rank,
        )
    )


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


def _read_member_view(
    mm: mmap.mmap,
    view: memoryview,
    member_base: int,
    member_stride: int,
    specs: tuple[TensorSpec, ...],
    path_name: str,
    label: str,
) -> PvvepMemberView:
    """Zero-copy reads & validates all 64B-aligned tensors for one ensemble member."""
    if (member_base % PVVEP_ALIGN) != 0:
        raise ValueError(f"{path_name}: {label} unaligned ({member_base})")
    cursor = member_base
    tensors: dict[str, np.ndarray] = {}
    offsets: dict[str, int] = {}
    for spec in specs:
        if (cursor % PVVEP_ALIGN) != 0:
            raise ValueError(f"{path_name}: {label} tensor {spec.name} unaligned")
        raw_bytes = spec.numel * 4
        padded_bytes = align64(raw_bytes)
        arr = np.frombuffer(mm, dtype="<f4", count=spec.numel, offset=cursor)
        if spec.raw_shape:
            arr = arr.reshape(spec.raw_shape)
        arr.flags.writeable = False
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{path_name}: {label} tensor '{spec.name}' non-finite")
        pad_bytes = padded_bytes - raw_bytes
        if pad_bytes > 0 and any(view[cursor + raw_bytes : cursor + padded_bytes]):
            raise ValueError(f"{path_name}: {label} tensor '{spec.name}' non-zero 64B tail padding")
        tensors[spec.name] = arr
        offsets[spec.name] = cursor
        cursor += padded_bytes
    if cursor - member_base != member_stride:
        raise ValueError(f"{path_name}: {label} stride mismatch ({cursor - member_base} != {member_stride})")
    return PvvepMemberView(tensors=tensors, tensor_offsets=offsets)


def _validate_blis_dims_header(prefix: str, dims: tuple[tuple[str, int], ...]) -> None:
    for name, val in dims:
        if val < 16 or (val % 16) != 0:
            raise ValueError(f"{prefix} {name}={val} must be >= 16 and divisible by 16")


# ---------------------------------------------------------------------------
# Fail-Closed 512B PVVEP02 Independent Dual-Tower Header & Zero-Copy Reader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pvvep02Header:
    """Typed mirror of the 512-byte 64B-aligned PVVEP02 header with fail-closed validation."""

    version: int
    flags: int
    payload_offset: int
    payload_bytes: int
    s3d_payload_offset: int
    s3d_member_stride_bytes: int
    evo_payload_offset: int
    evo_member_stride_bytes: int
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes
    # Struct3dTowerV2 block [104..184)
    num_members_3d: int
    s3d_hidden_dim: int
    s3d_msg_dim: int
    s3d_ffn_dim: int
    s3d_j_head_hidden: int
    s3d_global_ctx_bottleneck: int
    s3d_num_layers: int
    s3d_k_neighbors: int
    s3d_partner_k_neighbors: int
    s3d_max_partner_nodes: int
    s3d_node_in_dim: int
    s3d_edge_in_dim: int
    s3d_num_rbf: int
    s3d_max_rel_pos: int
    s3d_aux_heads_exported: int
    s3d_reserved_u32: int
    s3d_ln_eps: float
    s3d_rbf_d_min: float
    s3d_rbf_d_max: float
    s3d_partner_cutoff_angstrom: float
    # EvoTowerV2 block [184..252)
    num_members_evo: int
    evo_hidden_dim: int
    evo_msg_dim: int
    evo_ffn_dim: int
    evo_j_head_hidden: int
    evo_global_ctx_bottleneck: int
    evo_num_layers: int
    evo_k_neighbors: int
    evo_node_in_dim: int
    evo_edge_in_dim: int
    evo_max_rel_pos: int
    evo_pssm_skip_hidden: int
    evo_clade_skip_hidden: int
    evo_ln_eps: float
    evo_pssm_skip_eps: float
    evo_pssm_skip_max_scale: float
    evo_clade_skip_max_scale: float
    # Fusion & Metadata block [252..280)
    fusion_mode: int = PVVEP02_FUSION_PER_RESIDUE_CONVEX
    ensemble_combine_mode: int = PVVEP02_ENSEMBLE_MEAN_POTTS
    weight_dtype: int = PVVEP02_WEIGHT_DTYPE_FP32_BLIS
    fusion_weight: float = PVVEP02_DEFAULT_FUSION_WEIGHT
    neff_ramp_k: float = PVVEP02_DEFAULT_NEFF_RAMP_K
    rms_eps: float = PVVEP02_DEFAULT_RMS_EPS
    rms_min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE
    # EvoTowerV2.1 extension block [280..288)
    evo_pssm_blosum_k: float = 0.0
    evo_js_shrink_k: float = 0.0
    # EvoTowerV3.0 extension block [288..308) (all zero-when-unset fail-closed)
    evo_ctmc_k: float = 0.0
    evo_gemme_skip_hidden: int = 0
    evo_gemme_skip_max_scale: float = 0.0
    evo_j_low_rank: int = 0
    fusion_cons_lambda: float = 0.0
    # EvoTowerV3.1 extension block [308..312) (f32 in [0.0, 1.0], 0.0 = pure EvoTower)
    fusion_gemme_alpha: float = 0.0

    @property
    def has_struct3d(self) -> bool:
        return (self.flags & PVVEP02_FLAG_HAS_STRUCT3D) != 0

    @property
    def has_evo(self) -> bool:
        return (self.flags & PVVEP02_FLAG_HAS_EVO) != 0

    @property
    def evo_use_pssm_skip(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_PSSM_SKIP) != 0

    @property
    def evo_use_clade_skip(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_CLADE_SKIP) != 0

    @property
    def evo_use_pssm_blosum(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM) != 0

    @property
    def evo_use_js_shrink(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_JS_SHRINK) != 0

    @property
    def evo_use_gemme_wtfree(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_GEMME_WTFREE) != 0

    @property
    def evo_use_ctmc_prior(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_CTMC_PRIOR) != 0

    @property
    def evo_use_low_rank_j(self) -> bool:
        return (self.flags & PVVEP02_FLAG_EVO_USE_LOW_RANK_J) != 0

    @property
    def fusion_mode_name(self) -> str:
        if self.fusion_mode == PVVEP02_FUSION_PER_RESIDUE_CONVEX:
            return "per_residue_convex"
        if self.fusion_mode == PVVEP02_FUSION_C3D_GATED_ADDITIVE:
            return "c3d_gated_additive"
        if self.fusion_mode == PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS:
            return "c3d_gated_additive_cons"
        return "global"

    def __post_init__(self) -> None:
        if self.version != PVVEP02_VERSION:
            raise ValueError(f"PVVEP02 unsupported version {self.version} (expected {PVVEP02_VERSION})")
        if (self.flags & ~PVVEP02_KNOWN_FLAGS_MASK) != 0:
            raise ValueError(f"PVVEP02 unsupported unknown flag bits {self.flags:#x}")
        if self.num_members_3d < 0 or self.num_members_3d > PVVEP02_MAX_MEMBERS:
            raise ValueError(f"PVVEP02 num_members_3d {self.num_members_3d} out of 0..={PVVEP02_MAX_MEMBERS}")
        if self.num_members_evo < 0 or self.num_members_evo > PVVEP02_MAX_MEMBERS:
            raise ValueError(f"PVVEP02 num_members_evo {self.num_members_evo} out of 0..={PVVEP02_MAX_MEMBERS}")
        if self.num_members_3d == 0 and self.num_members_evo == 0:
            raise ValueError("PVVEP02 requires at least one Struct3d or Evo member")
        if self.has_struct3d != (self.num_members_3d > 0):
            raise ValueError(
                f"PVVEP02 HAS_STRUCT3D flag ({self.has_struct3d}) inconsistent with num_members_3d={self.num_members_3d}"
            )
        if self.has_evo != (self.num_members_evo > 0):
            raise ValueError(
                f"PVVEP02 HAS_EVO flag ({self.has_evo}) inconsistent with num_members_evo={self.num_members_evo}"
            )
        if self.num_members_evo == 0 and (
            self.evo_use_pssm_skip
            or self.evo_use_clade_skip
            or self.evo_use_pssm_blosum
            or self.evo_use_js_shrink
            or self.evo_use_gemme_wtfree
            or self.evo_use_ctmc_prior
            or self.evo_use_low_rank_j
        ):
            raise ValueError("PVVEP02 Evo feature flags cannot be set when num_members_evo == 0")
        if self.evo_use_pssm_blosum and not self.evo_use_pssm_skip:
            raise ValueError("PVVEP02 EVO_USE_PSSM_BLOSUM flag requires EVO_USE_PSSM_SKIP flag")
        if self.evo_use_ctmc_prior and not self.evo_use_pssm_skip:
            raise ValueError("PVVEP02 EVO_USE_CTMC_PRIOR flag requires EVO_USE_PSSM_SKIP flag")
        if self.evo_use_ctmc_prior and self.evo_use_pssm_blosum:
            raise ValueError("PVVEP02 EVO_USE_CTMC_PRIOR and EVO_USE_PSSM_BLOSUM flags are mutually exclusive")
        if self.evo_use_pssm_blosum:
            if not math.isfinite(self.evo_pssm_blosum_k) or self.evo_pssm_blosum_k <= 0.0:
                raise ValueError(f"PVVEP02 invalid evo_pssm_blosum_k {self.evo_pssm_blosum_k!r}")
        else:
            if self.evo_pssm_blosum_k != 0.0:
                raise ValueError(
                    f"PVVEP02 evo_pssm_blosum_k must be 0.0 when EVO_USE_PSSM_BLOSUM is unset, got {self.evo_pssm_blosum_k!r}"
                )
        if self.evo_use_js_shrink:
            if not math.isfinite(self.evo_js_shrink_k) or self.evo_js_shrink_k <= 0.0:
                raise ValueError(f"PVVEP02 invalid evo_js_shrink_k {self.evo_js_shrink_k!r}")
        else:
            if self.evo_js_shrink_k != 0.0:
                raise ValueError(
                    f"PVVEP02 evo_js_shrink_k must be 0.0 when EVO_USE_JS_SHRINK is unset, got {self.evo_js_shrink_k!r}"
                )
        if self.evo_use_ctmc_prior:
            if not math.isfinite(self.evo_ctmc_k) or self.evo_ctmc_k <= 0.0:
                raise ValueError(f"PVVEP02 invalid evo_ctmc_k {self.evo_ctmc_k!r}")
        else:
            if self.evo_ctmc_k != 0.0:
                raise ValueError(
                    f"PVVEP02 evo_ctmc_k must be 0.0 when EVO_USE_CTMC_PRIOR is unset, got {self.evo_ctmc_k!r}"
                )
        if self.evo_use_gemme_wtfree:
            if self.evo_gemme_skip_hidden < 1:
                raise ValueError(f"PVVEP02 invalid evo_gemme_skip_hidden {self.evo_gemme_skip_hidden}")
            if not math.isfinite(self.evo_gemme_skip_max_scale) or self.evo_gemme_skip_max_scale <= 0.0:
                raise ValueError(f"PVVEP02 invalid evo_gemme_skip_max_scale {self.evo_gemme_skip_max_scale!r}")
        else:
            if self.evo_gemme_skip_hidden != 0:
                raise ValueError(
                    f"PVVEP02 evo_gemme_skip_hidden must be 0 when EVO_USE_GEMME_WTFREE is unset, got {self.evo_gemme_skip_hidden}"
                )
            if self.evo_gemme_skip_max_scale != 0.0:
                raise ValueError(
                    f"PVVEP02 evo_gemme_skip_max_scale must be 0.0 when EVO_USE_GEMME_WTFREE is unset, got {self.evo_gemme_skip_max_scale!r}"
                )
        if self.evo_use_low_rank_j:
            if self.evo_j_low_rank < 1 or self.evo_j_low_rank > NUM_AA_CHANNELS:
                raise ValueError(f"PVVEP02 evo_j_low_rank must be in 1..={NUM_AA_CHANNELS}, got {self.evo_j_low_rank}")
        else:
            if self.evo_j_low_rank != 0:
                raise ValueError(
                    f"PVVEP02 evo_j_low_rank must be 0 when EVO_USE_LOW_RANK_J is unset, got {self.evo_j_low_rank}"
                )
        if self.s3d_aux_heads_exported != 0:
            raise ValueError(
                f"PVVEP02 invariant violated: s3d_aux_heads_exported must be 0, got {self.s3d_aux_heads_exported}"
            )
        if self.s3d_reserved_u32 != 0:
            raise ValueError(f"PVVEP02 s3d_reserved_u32 must be 0, got {self.s3d_reserved_u32}")
        if self.fusion_mode not in (
            PVVEP02_FUSION_GLOBAL,
            PVVEP02_FUSION_PER_RESIDUE_CONVEX,
            PVVEP02_FUSION_C3D_GATED_ADDITIVE,
            PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS,
        ):
            raise ValueError(f"PVVEP02 unsupported fusion_mode {self.fusion_mode}")
        if self.fusion_mode == PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS:
            if not math.isfinite(self.fusion_cons_lambda) or self.fusion_cons_lambda < 0.0 or self.fusion_cons_lambda > 1.0:
                raise ValueError(f"PVVEP02 invalid fusion_cons_lambda {self.fusion_cons_lambda!r} (expected [0.0, 1.0])")
        else:
            if self.fusion_cons_lambda != 0.0:
                raise ValueError(
                    f"PVVEP02 fusion_cons_lambda must be 0.0 when fusion_mode != 3, got {self.fusion_cons_lambda!r}"
                )
        if not math.isfinite(self.fusion_gemme_alpha) or self.fusion_gemme_alpha < 0.0 or self.fusion_gemme_alpha > 1.0:
            raise ValueError(f"PVVEP02 invalid fusion_gemme_alpha {self.fusion_gemme_alpha!r} (expected [0.0, 1.0])")
        if self.fusion_gemme_alpha > 0.0 and not self.has_evo:
            raise ValueError("PVVEP02 fusion_gemme_alpha > 0.0 requires FLAG_HAS_EVO (num_members_evo > 0)")
        if self.ensemble_combine_mode != PVVEP02_ENSEMBLE_MEAN_POTTS:
            raise ValueError(f"PVVEP02 unsupported ensemble_combine_mode {self.ensemble_combine_mode}")
        if self.weight_dtype != PVVEP02_WEIGHT_DTYPE_FP32_BLIS:
            raise ValueError(f"PVVEP02 unsupported weight_dtype {self.weight_dtype}")
        if not math.isfinite(self.fusion_weight) or self.fusion_weight < 0.0:
            raise ValueError(f"PVVEP02 invalid fusion_weight {self.fusion_weight!r}")
        if not math.isfinite(self.neff_ramp_k) or self.neff_ramp_k <= 0.0:
            raise ValueError(f"PVVEP02 invalid neff_ramp_k {self.neff_ramp_k!r}")
        if not math.isfinite(self.rms_eps) or self.rms_eps <= 0.0:
            raise ValueError(f"PVVEP02 invalid rms_eps {self.rms_eps!r}")
        if not math.isfinite(self.rms_min_scale) or self.rms_min_scale <= 0.0:
            raise ValueError(f"PVVEP02 invalid rms_min_scale {self.rms_min_scale!r}")
        if len(self.payload_sha256) != 32:
            raise ValueError("PVVEP02 payload_sha256 must be 32 bytes")
        if self.payload_offset != PVVEP02_HEADER_BYTES or (self.payload_offset % PVVEP02_ALIGN) != 0:
            raise ValueError(f"PVVEP02 payload_offset {self.payload_offset} != {PVVEP02_HEADER_BYTES}")

        if self.num_members_3d > 0:
            _validate_blis_dims_header(
                "PVVEP02 Struct3d",
                (
                    ("s3d_hidden_dim", self.s3d_hidden_dim),
                    ("s3d_msg_dim", self.s3d_msg_dim),
                    ("s3d_ffn_dim", self.s3d_ffn_dim),
                    ("s3d_j_head_hidden", self.s3d_j_head_hidden),
                    ("s3d_global_ctx_bottleneck", self.s3d_global_ctx_bottleneck),
                ),
            )
            if self.s3d_num_layers < 1:
                raise ValueError(f"PVVEP02 s3d_num_layers must be >= 1, got {self.s3d_num_layers}")
            if self.s3d_k_neighbors < 4:
                raise ValueError(f"PVVEP02 s3d_k_neighbors must be >= 4, got {self.s3d_k_neighbors}")
            if self.s3d_partner_k_neighbors < 0:
                raise ValueError(f"PVVEP02 s3d_partner_k_neighbors must be >= 0, got {self.s3d_partner_k_neighbors}")
            if self.s3d_max_partner_nodes < 0 or self.s3d_max_partner_nodes > MAX_PARTNER_RESIDUES:
                raise ValueError(
                    f"PVVEP02 s3d_max_partner_nodes {self.s3d_max_partner_nodes} out of 0..={MAX_PARTNER_RESIDUES}"
                )
            if self.s3d_node_in_dim != PVVEP02_STRUCT3D_NODE_IN_DIM:
                raise ValueError(
                    f"PVVEP02 s3d_node_in_dim {self.s3d_node_in_dim} != {PVVEP02_STRUCT3D_NODE_IN_DIM}"
                )
            if self.s3d_num_rbf < 4 or self.s3d_max_rel_pos < 4:
                raise ValueError(
                    f"PVVEP02 invalid s3d_num_rbf={self.s3d_num_rbf} or s3d_max_rel_pos={self.s3d_max_rel_pos}"
                )
            exp_s3d_edge = compute_pvvep02_struct3d_edge_in_dim(self.s3d_num_rbf, self.s3d_max_rel_pos)
            if self.s3d_edge_in_dim != exp_s3d_edge:
                raise ValueError(f"PVVEP02 s3d_edge_in_dim {self.s3d_edge_in_dim} != {exp_s3d_edge}")
            if not math.isfinite(self.s3d_ln_eps) or self.s3d_ln_eps <= 0.0:
                raise ValueError(f"PVVEP02 invalid s3d_ln_eps {self.s3d_ln_eps!r}")
            if not (
                math.isfinite(self.s3d_rbf_d_min)
                and math.isfinite(self.s3d_rbf_d_max)
                and self.s3d_rbf_d_max > self.s3d_rbf_d_min
            ):
                raise ValueError(f"PVVEP02 invalid s3d RBF bounds [{self.s3d_rbf_d_min}, {self.s3d_rbf_d_max}]")
            if not math.isfinite(self.s3d_partner_cutoff_angstrom) or self.s3d_partner_cutoff_angstrom <= 0.0:
                raise ValueError(f"PVVEP02 invalid s3d_partner_cutoff_angstrom {self.s3d_partner_cutoff_angstrom!r}")
            exp_s3d_stride = self.expected_s3d_member_stride()
            if self.s3d_member_stride_bytes != exp_s3d_stride or (self.s3d_member_stride_bytes % PVVEP02_ALIGN) != 0:
                raise ValueError(
                    f"PVVEP02 s3d_member_stride_bytes {self.s3d_member_stride_bytes} != {exp_s3d_stride}"
                )
            if self.s3d_payload_offset != PVVEP02_HEADER_BYTES or (self.s3d_payload_offset % PVVEP02_ALIGN) != 0:
                raise ValueError(
                    f"PVVEP02 s3d_payload_offset {self.s3d_payload_offset} != {PVVEP02_HEADER_BYTES}"
                )
        else:
            if self.s3d_payload_offset != 0 or self.s3d_member_stride_bytes != 0:
                raise ValueError("PVVEP02 s3d offsets/strides must be 0 when num_members_3d == 0")

        if self.num_members_evo > 0:
            _validate_blis_dims_header(
                "PVVEP02 Evo",
                (
                    ("evo_hidden_dim", self.evo_hidden_dim),
                    ("evo_msg_dim", self.evo_msg_dim),
                    ("evo_ffn_dim", self.evo_ffn_dim),
                    ("evo_j_head_hidden", self.evo_j_head_hidden),
                    ("evo_global_ctx_bottleneck", self.evo_global_ctx_bottleneck),
                ),
            )
            if self.evo_num_layers < 1:
                raise ValueError(f"PVVEP02 evo_num_layers must be >= 1, got {self.evo_num_layers}")
            if self.evo_k_neighbors < 4:
                raise ValueError(f"PVVEP02 evo_k_neighbors must be >= 4, got {self.evo_k_neighbors}")
            if self.evo_max_rel_pos < 4:
                raise ValueError(f"PVVEP02 evo_max_rel_pos must be >= 4, got {self.evo_max_rel_pos}")
            exp_evo_node_in = PVVEP02_EVO_NODE_IN_DIM_V3 if self.evo_use_gemme_wtfree else PVVEP02_EVO_NODE_IN_DIM
            if self.evo_node_in_dim != exp_evo_node_in:
                raise ValueError(f"PVVEP02 evo_node_in_dim {self.evo_node_in_dim} != {exp_evo_node_in}")
            exp_evo_edge = compute_pvvep02_evo_edge_in_dim(self.evo_max_rel_pos)
            if self.evo_edge_in_dim != exp_evo_edge:
                raise ValueError(f"PVVEP02 evo_edge_in_dim {self.evo_edge_in_dim} != {exp_evo_edge}")
            if not math.isfinite(self.evo_ln_eps) or self.evo_ln_eps <= 0.0:
                raise ValueError(f"PVVEP02 invalid evo_ln_eps {self.evo_ln_eps!r}")
            if self.evo_use_pssm_skip:
                if self.evo_pssm_skip_hidden < 1:
                    raise ValueError(f"PVVEP02 invalid evo_pssm_skip_hidden {self.evo_pssm_skip_hidden}")
                if not math.isfinite(self.evo_pssm_skip_eps) or self.evo_pssm_skip_eps <= 0.0:
                    raise ValueError(f"PVVEP02 invalid evo_pssm_skip_eps {self.evo_pssm_skip_eps!r}")
                if not math.isfinite(self.evo_pssm_skip_max_scale) or self.evo_pssm_skip_max_scale <= 0.0:
                    raise ValueError(f"PVVEP02 invalid evo_pssm_skip_max_scale {self.evo_pssm_skip_max_scale!r}")
            if self.evo_use_clade_skip:
                if self.evo_clade_skip_hidden < 1:
                    raise ValueError(f"PVVEP02 invalid evo_clade_skip_hidden {self.evo_clade_skip_hidden}")
                if not math.isfinite(self.evo_clade_skip_max_scale) or self.evo_clade_skip_max_scale <= 0.0:
                    raise ValueError(f"PVVEP02 invalid evo_clade_skip_max_scale {self.evo_clade_skip_max_scale!r}")
            exp_evo_stride = self.expected_evo_member_stride()
            if self.evo_member_stride_bytes != exp_evo_stride or (self.evo_member_stride_bytes % PVVEP02_ALIGN) != 0:
                raise ValueError(
                    f"PVVEP02 evo_member_stride_bytes {self.evo_member_stride_bytes} != {exp_evo_stride}"
                )
            exp_evo_off = (
                self.s3d_payload_offset + self.num_members_3d * self.s3d_member_stride_bytes
                if self.num_members_3d > 0
                else PVVEP02_HEADER_BYTES
            )
            if self.evo_payload_offset != exp_evo_off or (self.evo_payload_offset % PVVEP02_ALIGN) != 0:
                raise ValueError(f"PVVEP02 evo_payload_offset {self.evo_payload_offset} != {exp_evo_off}")
        else:
            if self.evo_payload_offset != 0 or self.evo_member_stride_bytes != 0:
                raise ValueError("PVVEP02 evo offsets/strides must be 0 when num_members_evo == 0")

        exp_payload = (
            self.num_members_3d * self.s3d_member_stride_bytes
            + self.num_members_evo * self.evo_member_stride_bytes
        )
        if self.payload_bytes != exp_payload or (self.payload_bytes % PVVEP02_ALIGN) != 0:
            raise ValueError(f"PVVEP02 payload_bytes {self.payload_bytes} != {exp_payload}")

    def expected_s3d_member_stride(self) -> int:
        if self.num_members_3d == 0:
            return 0
        return compute_pvvep02_struct3d_member_stride_bytes(
            hidden_dim=self.s3d_hidden_dim,
            msg_dim=self.s3d_msg_dim,
            ffn_dim=self.s3d_ffn_dim,
            j_head_hidden=self.s3d_j_head_hidden,
            global_ctx_bottleneck=self.s3d_global_ctx_bottleneck,
            num_layers=self.s3d_num_layers,
            node_in_dim=self.s3d_node_in_dim,
            edge_in_dim=self.s3d_edge_in_dim,
        )

    def expected_evo_member_stride(self) -> int:
        if self.num_members_evo == 0:
            return 0
        return compute_pvvep02_evo_member_stride_bytes(
            hidden_dim=self.evo_hidden_dim,
            msg_dim=self.evo_msg_dim,
            ffn_dim=self.evo_ffn_dim,
            j_head_hidden=self.evo_j_head_hidden,
            global_ctx_bottleneck=self.evo_global_ctx_bottleneck,
            num_layers=self.evo_num_layers,
            node_in_dim=self.evo_node_in_dim,
            edge_in_dim=self.evo_edge_in_dim,
            use_pssm_skip=self.evo_use_pssm_skip,
            pssm_skip_hidden=self.evo_pssm_skip_hidden,
            use_pssm_blosum=self.evo_use_pssm_blosum,
            use_ctmc_prior=self.evo_use_ctmc_prior,
            use_clade_skip=self.evo_use_clade_skip,
            clade_skip_hidden=self.evo_clade_skip_hidden,
            use_gemme_wtfree=self.evo_use_gemme_wtfree,
            gemme_skip_hidden=self.evo_gemme_skip_hidden,
            j_low_rank=self.evo_j_low_rank,
        )

    def pack(self) -> bytes:
        def _nz(val: float) -> float:
            return 0.0 if val == 0.0 else float(val)

        raw_zero = _PVVEP02_HEADER_STRUCT.pack(
            PVVEP02_MAGIC,
            self.version,
            self.flags,
            self.payload_offset,
            self.payload_bytes,
            self.s3d_payload_offset,
            self.s3d_member_stride_bytes,
            self.evo_payload_offset,
            self.evo_member_stride_bytes,
            self.payload_crc32c,
            0,
            self.payload_sha256,
            # Struct3dTowerV2 block (16*u32 + 4*f32)
            self.num_members_3d,
            self.s3d_hidden_dim,
            self.s3d_msg_dim,
            self.s3d_ffn_dim,
            self.s3d_j_head_hidden,
            self.s3d_global_ctx_bottleneck,
            self.s3d_num_layers,
            self.s3d_k_neighbors,
            self.s3d_partner_k_neighbors,
            self.s3d_max_partner_nodes,
            self.s3d_node_in_dim,
            self.s3d_edge_in_dim,
            self.s3d_num_rbf,
            self.s3d_max_rel_pos,
            self.s3d_aux_heads_exported,
            self.s3d_reserved_u32,
            self.s3d_ln_eps,
            self.s3d_rbf_d_min,
            self.s3d_rbf_d_max,
            self.s3d_partner_cutoff_angstrom,
            # EvoTowerV2 block (13*u32 + 4*f32)
            self.num_members_evo,
            self.evo_hidden_dim,
            self.evo_msg_dim,
            self.evo_ffn_dim,
            self.evo_j_head_hidden,
            self.evo_global_ctx_bottleneck,
            self.evo_num_layers,
            self.evo_k_neighbors,
            self.evo_node_in_dim,
            self.evo_edge_in_dim,
            self.evo_max_rel_pos,
            self.evo_pssm_skip_hidden,
            self.evo_clade_skip_hidden,
            self.evo_ln_eps,
            self.evo_pssm_skip_eps,
            self.evo_pssm_skip_max_scale,
            self.evo_clade_skip_max_scale,
            # Fusion & Metadata block (3*u32 + 4*f32)
            self.fusion_mode,
            self.ensemble_combine_mode,
            self.weight_dtype,
            self.fusion_weight,
            self.neff_ramp_k,
            self.rms_eps,
            self.rms_min_scale,
            # EvoTowerV2.1 extension block (2*f32)
            _nz(self.evo_pssm_blosum_k),
            _nz(self.evo_js_shrink_k),
            # EvoTowerV3.0 extension block (f32, u32, f32, u32, f32)
            _nz(self.evo_ctmc_k),
            self.evo_gemme_skip_hidden,
            _nz(self.evo_gemme_skip_max_scale),
            self.evo_j_low_rank,
            _nz(self.fusion_cons_lambda),
            # EvoTowerV3.1 extension block (f32)
            _nz(self.fusion_gemme_alpha),
            _ZERO_RESERVED_200,
        )
        # header_crc32c sits at [68..72) and spans [0..68) || [72..512)
        hdr_crc = crc32c(raw_zero[72:PVVEP02_HEADER_BYTES], init=crc32c(raw_zero[0:68]))
        return raw_zero[0:68] + struct.pack("<I", hdr_crc) + raw_zero[72:PVVEP02_HEADER_BYTES]

    @classmethod
    def from_bytes(cls, buf: bytes | memoryview) -> Pvvep02Header:
        if len(buf) < PVVEP02_HEADER_BYTES:
            raise ValueError(f"PVVEP02 buffer too short: {len(buf)} B < {PVVEP02_HEADER_BYTES} B")
        f = _PVVEP02_HEADER_STRUCT.unpack_from(buf, 0)
        magic = f[0]
        if magic != PVVEP02_MAGIC:
            raise ValueError(f"PVVEP02 invalid magic {magic!r}")
        stored_hdr_crc = int(f[10])
        actual_hdr_crc = crc32c(buf[72:PVVEP02_HEADER_BYTES], init=crc32c(buf[0:68]))
        if actual_hdr_crc != stored_hdr_crc:
            raise ValueError(
                f"PVVEP02 header CRC-32C mismatch (stored {stored_hdr_crc:#010x}, actual {actual_hdr_crc:#010x})"
            )
        reserved = bytes(f[64])
        if reserved != _ZERO_RESERVED_200:
            raise ValueError("PVVEP02 header reserved[200] bytes must all be zero")
        flags_raw = int(f[2])
        fusion_mode_raw = int(f[49])
        # Strict bit-level zero check (`0u32`, rejecting `-0.0`) on unset f32 extension fields
        if (flags_raw & PVVEP02_FLAG_EVO_USE_CTMC_PRIOR) == 0 and struct.unpack_from("<I", buf, 288)[0] != 0:
            raise ValueError("PVVEP02 evo_ctmc_k bits must be 0u32 when EVO_USE_CTMC_PRIOR is unset")
        if (flags_raw & PVVEP02_FLAG_EVO_USE_GEMME_WTFREE) == 0 and struct.unpack_from("<I", buf, 296)[0] != 0:
            raise ValueError("PVVEP02 evo_gemme_skip_max_scale bits must be 0u32 when EVO_USE_GEMME_WTFREE is unset")
        if fusion_mode_raw != PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS and struct.unpack_from("<I", buf, 304)[0] != 0:
            raise ValueError("PVVEP02 fusion_cons_lambda bits must be 0u32 when fusion_mode != 3")
        if struct.unpack_from("<I", buf, 308)[0] == 0x8000_0000:
            raise ValueError("PVVEP02 fusion_gemme_alpha bits must not be -0.0")
        return cls(
            version=int(f[1]),
            flags=flags_raw,
            payload_offset=int(f[3]),
            payload_bytes=int(f[4]),
            s3d_payload_offset=int(f[5]),
            s3d_member_stride_bytes=int(f[6]),
            evo_payload_offset=int(f[7]),
            evo_member_stride_bytes=int(f[8]),
            payload_crc32c=int(f[9]),
            header_crc32c=stored_hdr_crc,
            payload_sha256=bytes(f[11]),
            num_members_3d=int(f[12]),
            s3d_hidden_dim=int(f[13]),
            s3d_msg_dim=int(f[14]),
            s3d_ffn_dim=int(f[15]),
            s3d_j_head_hidden=int(f[16]),
            s3d_global_ctx_bottleneck=int(f[17]),
            s3d_num_layers=int(f[18]),
            s3d_k_neighbors=int(f[19]),
            s3d_partner_k_neighbors=int(f[20]),
            s3d_max_partner_nodes=int(f[21]),
            s3d_node_in_dim=int(f[22]),
            s3d_edge_in_dim=int(f[23]),
            s3d_num_rbf=int(f[24]),
            s3d_max_rel_pos=int(f[25]),
            s3d_aux_heads_exported=int(f[26]),
            s3d_reserved_u32=int(f[27]),
            s3d_ln_eps=float(f[28]),
            s3d_rbf_d_min=float(f[29]),
            s3d_rbf_d_max=float(f[30]),
            s3d_partner_cutoff_angstrom=float(f[31]),
            num_members_evo=int(f[32]),
            evo_hidden_dim=int(f[33]),
            evo_msg_dim=int(f[34]),
            evo_ffn_dim=int(f[35]),
            evo_j_head_hidden=int(f[36]),
            evo_global_ctx_bottleneck=int(f[37]),
            evo_num_layers=int(f[38]),
            evo_k_neighbors=int(f[39]),
            evo_node_in_dim=int(f[40]),
            evo_edge_in_dim=int(f[41]),
            evo_max_rel_pos=int(f[42]),
            evo_pssm_skip_hidden=int(f[43]),
            evo_clade_skip_hidden=int(f[44]),
            evo_ln_eps=float(f[45]),
            evo_pssm_skip_eps=float(f[46]),
            evo_pssm_skip_max_scale=float(f[47]),
            evo_clade_skip_max_scale=float(f[48]),
            fusion_mode=fusion_mode_raw,
            ensemble_combine_mode=int(f[50]),
            weight_dtype=int(f[51]),
            fusion_weight=float(f[52]),
            neff_ramp_k=float(f[53]),
            rms_eps=float(f[54]),
            rms_min_scale=float(f[55]),
            evo_pssm_blosum_k=float(f[56]),
            evo_js_shrink_k=float(f[57]),
            evo_ctmc_k=float(f[58]),
            evo_gemme_skip_hidden=int(f[59]),
            evo_gemme_skip_max_scale=float(f[60]),
            evo_j_low_rank=int(f[61]),
            fusion_cons_lambda=float(f[62]),
            fusion_gemme_alpha=float(f[63]),
        )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "magic": PVVEP02_MAGIC.rstrip(b"\x00").decode("ascii"),
            "version": self.version,
            "flags": self.flags,
            "has_struct3d": self.has_struct3d,
            "has_evo": self.has_evo,
            "evo_use_pssm_skip": self.evo_use_pssm_skip,
            "evo_use_clade_skip": self.evo_use_clade_skip,
            "evo_use_pssm_blosum": self.evo_use_pssm_blosum,
            "evo_use_js_shrink": self.evo_use_js_shrink,
            "evo_use_gemme_wtfree": self.evo_use_gemme_wtfree,
            "evo_use_ctmc_prior": self.evo_use_ctmc_prior,
            "evo_use_low_rank_j": self.evo_use_low_rank_j,
            "payload_offset": self.payload_offset,
            "payload_bytes": self.payload_bytes,
            "s3d_payload_offset": self.s3d_payload_offset,
            "s3d_member_stride_bytes": self.s3d_member_stride_bytes,
            "evo_payload_offset": self.evo_payload_offset,
            "evo_member_stride_bytes": self.evo_member_stride_bytes,
            "payload_crc32c": self.payload_crc32c,
            "header_crc32c": self.header_crc32c,
            "payload_sha256_hex": self.payload_sha256.hex(),
            "struct3d": {
                "num_members": self.num_members_3d,
                "hidden_dim": self.s3d_hidden_dim,
                "msg_dim": self.s3d_msg_dim,
                "ffn_dim": self.s3d_ffn_dim,
                "j_head_hidden": self.s3d_j_head_hidden,
                "global_ctx_bottleneck": self.s3d_global_ctx_bottleneck,
                "num_layers": self.s3d_num_layers,
                "k_neighbors": self.s3d_k_neighbors,
                "partner_k_neighbors": self.s3d_partner_k_neighbors,
                "max_partner_nodes": self.s3d_max_partner_nodes,
                "node_in_dim": self.s3d_node_in_dim,
                "edge_in_dim": self.s3d_edge_in_dim,
                "num_rbf": self.s3d_num_rbf,
                "max_rel_pos": self.s3d_max_rel_pos,
                "aux_heads_exported": self.s3d_aux_heads_exported,
                "ln_eps": self.s3d_ln_eps,
                "rbf_d_min": self.s3d_rbf_d_min,
                "rbf_d_max": self.s3d_rbf_d_max,
                "partner_cutoff_angstrom": self.s3d_partner_cutoff_angstrom,
            },
            "evo": {
                "num_members": self.num_members_evo,
                "hidden_dim": self.evo_hidden_dim,
                "msg_dim": self.evo_msg_dim,
                "ffn_dim": self.evo_ffn_dim,
                "j_head_hidden": self.evo_j_head_hidden,
                "global_ctx_bottleneck": self.evo_global_ctx_bottleneck,
                "num_layers": self.evo_num_layers,
                "k_neighbors": self.evo_k_neighbors,
                "node_in_dim": self.evo_node_in_dim,
                "edge_in_dim": self.evo_edge_in_dim,
                "max_rel_pos": self.evo_max_rel_pos,
                "use_pssm_skip": self.evo_use_pssm_skip,
                "pssm_skip_hidden": self.evo_pssm_skip_hidden,
                "pssm_skip_eps": self.evo_pssm_skip_eps,
                "pssm_skip_max_scale": self.evo_pssm_skip_max_scale,
                "use_pssm_blosum": self.evo_use_pssm_blosum,
                "pssm_blosum_k": self.evo_pssm_blosum_k,
                "use_ctmc_prior": self.evo_use_ctmc_prior,
                "ctmc_k": self.evo_ctmc_k,
                "use_js_shrink": self.evo_use_js_shrink,
                "js_shrink_k": self.evo_js_shrink_k,
                "use_clade_skip": self.evo_use_clade_skip,
                "clade_skip_hidden": self.evo_clade_skip_hidden,
                "clade_skip_max_scale": self.evo_clade_skip_max_scale,
                "use_gemme_wtfree": self.evo_use_gemme_wtfree,
                "gemme_skip_hidden": self.evo_gemme_skip_hidden,
                "gemme_skip_max_scale": self.evo_gemme_skip_max_scale,
                "use_low_rank_j": self.evo_use_low_rank_j,
                "j_low_rank": self.evo_j_low_rank,
                "ln_eps": self.evo_ln_eps,
            },
            "fusion": {
                "fusion_mode": self.fusion_mode,
                "fusion_mode_name": self.fusion_mode_name,
                "ensemble_combine_mode": self.ensemble_combine_mode,
                "weight_dtype": self.weight_dtype,
                "fusion_weight": self.fusion_weight,
                "neff_ramp_k": self.neff_ramp_k,
                "rms_eps": self.rms_eps,
                "rms_min_scale": self.rms_min_scale,
                "fusion_cons_lambda": self.fusion_cons_lambda,
                "fusion_gemme_alpha": self.fusion_gemme_alpha,
            },
        }


class MmapPvvep02Model:
    """Zero-copy read-only mmap reader and fail-closed integrity validator for PVVEP02."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mmap: mmap.mmap | None = None
        self.header: Pvvep02Header
        self.struct3d_members: tuple[PvvepMemberView, ...] = ()
        self.evo_members: tuple[PvvepMemberView, ...] = ()
        try:
            file_size = os.fstat(self._file.fileno()).st_size
            if file_size < PVVEP02_HEADER_BYTES:
                raise ValueError(f"{self.path.name}: file too short ({file_size} B < {PVVEP02_HEADER_BYTES} B)")
            mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmap = mm
            view = memoryview(mm)
            try:
                header = Pvvep02Header.from_bytes(view[:PVVEP02_HEADER_BYTES])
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

                s3d_members: list[PvvepMemberView] = []
                if header.num_members_3d > 0:
                    s3d_specs = _tensor_specs_for_pvvep02_struct3d(
                        hidden_dim=header.s3d_hidden_dim,
                        msg_dim=header.s3d_msg_dim,
                        ffn_dim=header.s3d_ffn_dim,
                        j_head_hidden=header.s3d_j_head_hidden,
                        global_ctx_bottleneck=header.s3d_global_ctx_bottleneck,
                        num_layers=header.s3d_num_layers,
                        node_in_dim=header.s3d_node_in_dim,
                        edge_in_dim=header.s3d_edge_in_dim,
                    )
                    for m_idx in range(header.num_members_3d):
                        base = header.s3d_payload_offset + m_idx * header.s3d_member_stride_bytes
                        s3d_members.append(
                            _read_member_view(
                                mm,
                                view,
                                base,
                                header.s3d_member_stride_bytes,
                                s3d_specs,
                                self.path.name,
                                f"struct3d member {m_idx}",
                            )
                        )

                evo_members: list[PvvepMemberView] = []
                if header.num_members_evo > 0:
                    evo_specs = _tensor_specs_for_pvvep02_evo(
                        hidden_dim=header.evo_hidden_dim,
                        msg_dim=header.evo_msg_dim,
                        ffn_dim=header.evo_ffn_dim,
                        j_head_hidden=header.evo_j_head_hidden,
                        global_ctx_bottleneck=header.evo_global_ctx_bottleneck,
                        num_layers=header.evo_num_layers,
                        node_in_dim=header.evo_node_in_dim,
                        edge_in_dim=header.evo_edge_in_dim,
                        use_pssm_skip=header.evo_use_pssm_skip,
                        pssm_skip_hidden=header.evo_pssm_skip_hidden,
                        use_pssm_blosum=header.evo_use_pssm_blosum,
                        use_ctmc_prior=header.evo_use_ctmc_prior,
                        use_clade_skip=header.evo_use_clade_skip,
                        clade_skip_hidden=header.evo_clade_skip_hidden,
                        use_gemme_wtfree=header.evo_use_gemme_wtfree,
                        gemme_skip_hidden=header.evo_gemme_skip_hidden,
                        j_low_rank=header.evo_j_low_rank,
                    )
                    for m_idx in range(header.num_members_evo):
                        base = header.evo_payload_offset + m_idx * header.evo_member_stride_bytes
                        evo_members.append(
                            _read_member_view(
                                mm,
                                view,
                                base,
                                header.evo_member_stride_bytes,
                                evo_specs,
                                self.path.name,
                                f"evo member {m_idx}",
                            )
                        )

                self.header = header
                self.struct3d_members = tuple(s3d_members)
                self.evo_members = tuple(evo_members)
            finally:
                view.release()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.struct3d_members = ()
        self.evo_members = ()
        if not self._file.closed:
            self._file.close()
        if self._mmap is not None and not self._mmap.closed:
            try:
                self._mmap.close()
            except BufferError:
                pass
        self._mmap = None

    def __enter__(self) -> MmapPvvep02Model:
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


def numpy_potts_conditional_logits(
    h_i: np.ndarray,  # [L, 20]
    J_ij: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    wt_aa: np.ndarray,  # [L] uint8
) -> np.ndarray:
    """Pure-NumPy exact Potts conditional logits `h_i + sum_j J_ij[:, wt_j]` (`[L, 20]`)."""
    seq_len, k = nbr_idx.shape
    safe_j = np.where(edge_mask, nbr_idx, 0)
    nbr_aa = wt_aa[safe_j].astype(np.int64)
    valid_nbr = edge_mask & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
    safe_aa = np.where(valid_nbr, nbr_aa, 0)

    ii = np.arange(seq_len)[:, None]
    kk = np.arange(k)[None, :]
    j_col = J_ij[ii, kk, :, safe_aa]
    return (h_i.astype(np.float32) + (j_col * valid_nbr[:, :, None].astype(np.float32)).sum(axis=1)).astype(
        np.float32
    )


def extract_struct3d_c3d_weights_numpy(
    base_node_feat: np.ndarray,  # [N, 67]
    query_len: int,
) -> np.ndarray:
    """Pure-NumPy per-residue 3D confidence `c_3d` (`0` if `!coord_mask`, `pLDDT/100` for AFDB, `1.0` for Exp)."""
    q_nf = np.asarray(base_node_feat[:query_len], dtype=np.float32)
    has_plddt = q_nf[:, 29] > 0.5
    return np.where(
        has_plddt,
        np.clip(q_nf[:, 28], np.float32(0.0), np.float32(1.0)),
        np.clip(q_nf[:, 34], np.float32(0.0), np.float32(1.0)),
    ).astype(np.float32)


def numpy_tower_rms_scale(
    h_i: np.ndarray,  # [L, 20]
    J_ij: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    wt_aa: np.ndarray,  # [L] uint8
    *,
    eps: float = PVVEP02_DEFAULT_RMS_EPS,
    min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE,
    site_weights: np.ndarray | None = None,  # [L] optional confidence weights (C3dGatedAdditive)
) -> float:
    """Pure-NumPy WT-free centered conditional-logit RMS scale matching `compute_tower_rms_scale`."""
    cond = numpy_potts_conditional_logits(h_i, J_ij, nbr_idx, edge_mask, wt_aa)
    z_c = cond - cond.mean(axis=-1, keepdims=True)
    if site_weights is not None:
        sq_site = np.mean(z_c * z_c, axis=-1, dtype=np.float32)
        sw = np.nan_to_num(np.asarray(site_weights, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sw = np.maximum(sw, np.float32(0.0))
        sw_sum = float(np.sum(sw, dtype=np.float32))
        if sw_sum > 0.0:
            mean_sq = float(np.sum(sq_site * sw, dtype=np.float32)) / sw_sum
        else:
            mean_sq = float(np.mean(sq_site, dtype=np.float32))
    else:
        mean_sq = float(np.mean(z_c * z_c, dtype=np.float32))
    return float(max(math.sqrt(mean_sq + float(eps)), float(min_scale)))


def numpy_matrix_rms_scale(
    mat: np.ndarray,  # [L, 20]
    *,
    eps: float = PVVEP02_DEFAULT_RMS_EPS,
    min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE,
    site_weights: np.ndarray | None = None,
) -> float:
    """Pure-NumPy WT-free centered RMS scale over an `[L, 20]` matrix matching Rust `compute_pvvep02_matrix_rms_scale`."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != NUM_AA_CHANNELS:
        return float(min_scale)
    z_c = arr - arr.mean(axis=-1, keepdims=True)
    if site_weights is not None:
        sq_site = np.mean(z_c * z_c, axis=-1, dtype=np.float32)
        sw = np.nan_to_num(np.asarray(site_weights, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sw = np.maximum(sw, np.float32(0.0))
        sw_sum = float(np.sum(sw, dtype=np.float32))
        if sw_sum > 0.0:
            mean_sq = float(np.sum(sq_site * sw, dtype=np.float32)) / sw_sum
        else:
            mean_sq = float(np.mean(sq_site, dtype=np.float32))
    else:
        mean_sq = float(np.mean(z_c * z_c, dtype=np.float32))
    return float(max(math.sqrt(mean_sq + float(eps)), float(min_scale)))


def numpy_blend_evo_with_prod_gemme(
    de_evo: np.ndarray,  # [L, 20]
    sigma_evo: float,
    prod_gemme_delta_e: np.ndarray | None,  # [L, 20] or [L*20]
    wt_aa: np.ndarray,  # [L] uint8
    *,
    fusion_gemme_alpha: float = 0.0,
    eps: float = PVVEP02_DEFAULT_RMS_EPS,
    min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE,
    site_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float | None, float]:
    """Pure-NumPy `v3.1` hybrid Prod Rust GEMME + EvoTower blend matching Rust `build_pvvep02_gemme_blend`.

    Returns `(de_evo_eff [L, 20], sigma_evo_eff, sigma_gemme_or_none, alpha_eff)`.
    Falls back cleanly to `(de_evo, sigma_evo, None, 0.0)` when `fusion_gemme_alpha <= 0.0`
    or `prod_gemme_delta_e` is `None` / shape-mismatched / all-zero.
    """
    de_e = np.asarray(de_evo, dtype=np.float32)
    alpha = float(fusion_gemme_alpha)
    if (
        not math.isfinite(alpha)
        or alpha <= 0.0
        or alpha > 1.0
        or prod_gemme_delta_e is None
        or de_e.ndim != 2
        or de_e.shape[1] != NUM_AA_CHANNELS
    ):
        return de_e, float(sigma_evo), None, 0.0

    seq_len = int(de_e.shape[0])
    g_raw = np.asarray(prod_gemme_delta_e, dtype=np.float32)
    if g_raw.size != seq_len * NUM_AA_CHANNELS:
        return de_e, float(sigma_evo), None, 0.0
    g = g_raw.reshape(seq_len, NUM_AA_CHANNELS).copy()
    g[~np.isfinite(g)] = 0.0
    wt = np.asarray(wt_aa, dtype=np.int64)
    valid_wt = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    g[~valid_wt, :] = 0.0
    valid_rows = np.nonzero(valid_wt)[0]
    g[valid_rows, wt[valid_rows]] = 0.0
    if not bool(np.any(g != 0.0)):
        return de_e, float(sigma_evo), None, 0.0

    sigma_gemme = numpy_matrix_rms_scale(g, eps=eps, min_scale=min_scale, site_weights=site_weights)
    inv_sig_e = np.float32(1.0 / max(float(sigma_evo), float(min_scale)))
    inv_sig_g = np.float32(1.0 / max(float(sigma_gemme), float(min_scale)))
    de_blend = (
        np.float32(1.0 - alpha) * (de_e * inv_sig_e) + np.float32(alpha) * (g * inv_sig_g)
    ).astype(np.float32)
    de_blend[~valid_wt, :] = 0.0
    de_blend[valid_rows, wt[valid_rows]] = 0.0
    sigma_evo_eff = numpy_matrix_rms_scale(de_blend, eps=eps, min_scale=min_scale, site_weights=site_weights)
    return de_blend, float(sigma_evo_eff), float(sigma_gemme), float(alpha)


def numpy_fuse_pvvep02_single_mutant(
    *,
    de_3d: np.ndarray | None,
    sigma_3d: float | None,
    de_evo: np.ndarray | None,
    sigma_evo: float | None,
    alpha_3d: np.ndarray,
    beta_evo: np.ndarray,
    wt_aa: np.ndarray,
    prod_gemme_delta_e: np.ndarray | None = None,
    fusion_gemme_alpha: float = 0.0,
    rms_eps: float = PVVEP02_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE,
    evo_site_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float | None, float | None, float]:
    """Pure-NumPy single-mutant fusion reference matching Rust `score_pvvep02_single_mutant` (`3D+MSA` & `msa_only`)."""
    seq_len = int(len(wt_aa))
    out = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    a3 = np.asarray(alpha_3d, dtype=np.float32)
    be = np.asarray(beta_evo, dtype=np.float32)
    if de_3d is not None and sigma_3d is not None:
        inv_s3 = np.float32(1.0 / max(float(sigma_3d), float(rms_min_scale)))
        out = out + a3[:, None] * (np.asarray(de_3d, dtype=np.float32) * inv_s3)

    sigma_gemme: float | None = None
    sigma_evo_eff: float | None = None
    alpha_eff = 0.0
    if de_evo is not None and sigma_evo is not None:
        de_eff, sig_eff, sigma_gemme, alpha_eff = numpy_blend_evo_with_prod_gemme(
            de_evo,
            float(sigma_evo),
            prod_gemme_delta_e,
            wt_aa,
            fusion_gemme_alpha=fusion_gemme_alpha,
            eps=rms_eps,
            min_scale=rms_min_scale,
            site_weights=evo_site_weights,
        )
        sigma_evo_eff = sig_eff
        inv_se = np.float32(1.0 / max(float(sig_eff), float(rms_min_scale)))
        out = out + be[:, None] * (de_eff * inv_se)
    return out.astype(np.float32), sigma_gemme, sigma_evo_eff, alpha_eff


def _numpy_tower_multi_epistasis(
    J_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    sigma: float,
    rms_min_scale: float,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    dedup: list[tuple[int, int]],
) -> float:
    inv_sig = 1.0 / float(max(float(sigma), float(rms_min_scale)))
    mut_map = {pos: aa for pos, aa in dedup}
    epi = 0.0
    for pos_i, m_i in dedup:
        w_i = int(wt_aa[pos_i])
        if w_i < 0 or w_i >= NUM_AA_CHANNELS:
            continue
        ai = float(site_weights[pos_i])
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
            w_ij = 0.5 * (ai + float(site_weights[pos_j]))
            if w_ij == 0.0:
                continue
            d_ep = (
                float(J_ij[pos_i, slot, m_i, m_j])
                - float(J_ij[pos_i, slot, m_i, w_j])
                - float(J_ij[pos_i, slot, w_i, m_j])
                + float(J_ij[pos_i, slot, w_i, w_j])
            )
            epi += w_ij * (d_ep * inv_sig)
    return 0.5 * epi


def numpy_fuse_pvvep02_multi_mutant(
    *,
    single_delta_e: np.ndarray,
    wt_aa: np.ndarray,
    mutations: list[tuple[int, int]],
    alpha_3d: np.ndarray,
    beta_evo: np.ndarray,
    s3d_potts: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,  # (J_ij, nbr_idx, edge_mask, sigma_3d)
    evo_potts: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,  # (J_ij, nbr_idx, edge_mask, sigma_evo)
    alpha_eff: float = 0.0,
    sigma_evo_eff: float | None = None,
    rms_min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Pure-NumPy multi-mutant fusion reference matching Rust `score_pvvep02_multi_mutant`."""
    if not mutations:
        return 0.0
    seq_len = int(len(wt_aa))
    dedup_map: dict[int, int] = {}
    for pos, aa in mutations:
        p, a = int(pos), int(aa)
        if 0 <= p < seq_len and 0 <= a < NUM_AA_CHANNELS:
            dedup_map[p] = a
    dedup = list(dedup_map.items())
    if not dedup:
        return 0.0
    total = sum(float(single_delta_e[p, a]) for p, a in dedup)
    if len(dedup) == 1:
        return total
    if s3d_potts is not None:
        j3, nbr3, em3, sig3 = s3d_potts
        total += _numpy_tower_multi_epistasis(j3, nbr3, em3, sig3, rms_min_scale, alpha_3d, wt_aa, dedup)
    if evo_potts is not None:
        je, nbre, eme, sige = evo_potts
        epi_e = _numpy_tower_multi_epistasis(je, nbre, eme, sige, rms_min_scale, beta_evo, wt_aa, dedup)
        if alpha_eff > 0.0 and sigma_evo_eff is not None:
            total += ((1.0 - float(alpha_eff)) / max(float(sigma_evo_eff), float(rms_min_scale))) * epi_e
        else:
            total += epi_e
    return total


# ---------------------------------------------------------------------------
# Pure-NumPy Zero-PyTorch PVVEP02 Reference Inference (`Struct3d` & `Evo`)
# ---------------------------------------------------------------------------


def _symmetrize_and_gauge_j_numpy(
    j_raw: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
) -> np.ndarray:
    recip_mask = (rev_edge_slot >= 0) & edge_mask
    safe_j = np.where(recip_mask, nbr_idx, 0)
    safe_rev = np.where(recip_mask, rev_edge_slot, 0)
    j_rev = j_raw[safe_j, safe_rev]
    j_sym = 0.5 * (j_raw + np.swapaxes(j_rev, -1, -2))
    j_sym = j_sym - j_sym.mean(axis=-1, keepdims=True)
    j_sym = j_sym - j_sym.mean(axis=-2, keepdims=True)
    return (j_sym * recip_mask.astype(np.float32)[:, :, None, None]).astype(np.float32)


def quarantine_struct3d_query_edges_numpy(
    nbr_idx: np.ndarray,  # [L_q, K_tot]
    edge_mask: np.ndarray,  # [L_q, K_tot] bool
    rev_edge_slot: np.ndarray,  # [L_q, K_tot] int
    same_chain: np.ndarray,  # [L_q, K_tot] float32
    query_len: int,
    k_query: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy single-protein Potts query-edge quarantine matching `quarantine_struct3d_query_edges`."""
    nbr_q_raw = np.asarray(nbr_idx[:, :k_query], dtype=np.int64)
    em_q_raw = np.asarray(edge_mask[:, :k_query], dtype=np.bool_)
    rev_q_raw = np.asarray(rev_edge_slot[:, :k_query], dtype=np.int64)
    sc_q_raw = np.asarray(same_chain[:, :k_query], dtype=np.float32)

    q_edge_mask = em_q_raw & (nbr_q_raw >= 0) & (nbr_q_raw < int(query_len)) & (sc_q_raw > 0.5)
    nbr_q = np.where(q_edge_mask, nbr_q_raw, 0).astype(np.int64)
    rev_ok = q_edge_mask & (rev_q_raw >= 0) & (rev_q_raw < int(k_query))
    rev_q = np.where(rev_ok, rev_q_raw, -1).astype(np.int64)
    return nbr_q, q_edge_mask, rev_q


def compute_struct3d_v2_geom_numpy(
    coord_n_ca_c_o: np.ndarray,  # [N, 4, 3] float32 (query + optional partner)
    coord_mask: np.ndarray,  # [N] bool
    torsion_pair_contig: np.ndarray,  # [max(N - 1, 0)] bool
    nbr_idx: np.ndarray,  # [L_q, K_tot] int
    edge_mask: np.ndarray,  # [L_q, K_tot] bool
    has_3d_edge: np.ndarray,  # [L_q, K_tot] bool
    rev_edge_slot: np.ndarray,  # [L_q, K_tot] int
    same_chain: np.ndarray,  # [L_q, K_tot] float32
    *,
    num_rbf: int = 16,
    max_rel_pos: int = 32,
    rbf_d_min: float = VEP_RBF_D_MIN,
    rbf_d_max: float = VEP_RBF_D_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy fp32 seam-free 3D geometry matching `compute_struct3d_v2_geom_torch`."""
    n_tot = int(coord_n_ca_c_o.shape[0])
    l_q, k_tot = nbr_idx.shape
    cm = np.asarray(coord_mask, dtype=np.bool_)
    coords = np.where(cm[:, None, None], np.asarray(coord_n_ca_c_o, dtype=np.float32), np.float32(0.0))
    n_xyz = coords[:, 0, :]
    ca_xyz = coords[:, 1, :]
    c_xyz = coords[:, 2, :]
    o_xyz = coords[:, 3, :]

    b = ca_xyz - n_xyz
    c = c_xyz - ca_xyz
    a = np.cross(b, c)
    cb_xyz = (
        np.float32(-0.582_734_3) * a
        + np.float32(0.568_028_3) * b
        + np.float32(-0.540_674_7) * c
        + ca_xyz
    )
    atoms5 = np.stack([n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz], axis=1)  # [N, 5, 3]

    torsions = np.zeros((n_tot, 9), dtype=np.float32)
    if n_tot >= 2:
        pair_b = np.asarray(torsion_pair_contig, dtype=np.bool_) & cm[:-1] & cm[1:]
        pair_f = pair_b.astype(np.float32)
        s_phi, c_phi = _dihedral_sin_cos_numpy(c_xyz[:-1], n_xyz[1:], ca_xyz[1:], c_xyz[1:])
        torsions[1:, 0] = np.where(pair_b, s_phi, np.float32(0.0))
        torsions[1:, 1] = np.where(pair_b, c_phi, np.float32(0.0))
        torsions[1:, 6] = pair_f

        s_psi, c_psi = _dihedral_sin_cos_numpy(n_xyz[:-1], ca_xyz[:-1], c_xyz[:-1], n_xyz[1:])
        torsions[:-1, 2] = np.where(pair_b, s_psi, np.float32(0.0))
        torsions[:-1, 3] = np.where(pair_b, c_psi, np.float32(0.0))
        torsions[:-1, 7] = pair_f

        s_omg, c_omg = _dihedral_sin_cos_numpy(ca_xyz[:-1], c_xyz[:-1], n_xyz[1:], ca_xyz[1:])
        torsions[1:, 4] = np.where(pair_b, s_omg, np.float32(0.0))
        torsions[1:, 5] = np.where(pair_b, c_omg, np.float32(0.0))
        torsions[1:, 8] = pair_f

    u1 = c_xyz - ca_xyz
    e1 = u1 / np.sqrt(np.sum(u1 * u1, axis=-1, keepdims=True) + np.float32(_FRAME_EPS))
    u2 = n_xyz - ca_xyz
    v2 = u2 - np.sum(u2 * e1, axis=-1, keepdims=True) * e1
    e2 = v2 / np.sqrt(np.sum(v2 * v2, axis=-1, keepdims=True) + np.float32(_FRAME_EPS))
    e3 = np.cross(e1, e2)
    frames = np.stack([e1, e2, e3], axis=-1).astype(np.float32)
    frames = np.where(cm[:, None, None], frames, np.float32(0.0))

    em = np.asarray(edge_mask, dtype=np.bool_)
    safe_j = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(n_tot - 1, 0))
    h3d_f = (np.asarray(has_3d_edge, dtype=np.bool_) & em).astype(np.float32)
    em_f = em.astype(np.float32)

    atoms_i = atoms5[:l_q, _PAIR_25_SRC_NP, :][:, None, :, :]  # [L_q, 1, 25, 3]
    atoms_j = atoms5[safe_j][:, :, _PAIR_25_DST_NP, :]  # [L_q, K_tot, 25, 3]
    diff = atoms_i - atoms_j
    dists = np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32) + np.float32(_FRAME_EPS))

    d_mu = np.linspace(rbf_d_min, rbf_d_max, num_rbf, dtype=np.float32)
    d_sigma = np.float32((rbf_d_max - rbf_d_min) / float(num_rbf))
    rbf = np.exp(-(((dists[..., None] - d_mu[None, None, None, :]) / d_sigma) ** 2)).astype(np.float32)
    rbf = rbf.reshape(l_q, k_tot, VEP_NUM_PAIR_ATOMS * num_rbf) * h3d_f[:, :, None]

    frames_q = frames[:l_q]
    ca_q = ca_xyz[:l_q]
    d_ca = ca_xyz[safe_j] - ca_q[:, None, :]
    d_ca_unit = d_ca / np.sqrt(np.sum(d_ca * d_ca, axis=-1, keepdims=True) + np.float32(_FRAME_EPS))
    dir_ca = np.einsum("lij,lki->lkj", frames_q, d_ca_unit)

    d_cb = cb_xyz[safe_j] - ca_q[:, None, :]
    d_cb_unit = d_cb / np.sqrt(np.sum(d_cb * d_cb, axis=-1, keepdims=True) + np.float32(_FRAME_EPS))
    dir_cb = np.einsum("lij,lki->lkj", frames_q, d_cb_unit)

    rel_rot = np.einsum("lai,lkaj->lkij", frames_q, frames[safe_j]).reshape(l_q, k_tot, 9)
    se3_feat = np.concatenate([dir_ca, dir_cb, rel_rot], axis=-1).astype(np.float32) * h3d_f[:, :, None]

    n_pos_bins = 2 * max_rel_pos + 1
    pos_i = np.arange(l_q, dtype=np.int64)[:, None]
    rel_pos_same = np.clip(safe_j - pos_i, -max_rel_pos, max_rel_pos) + max_rel_pos
    same_chain_b = (np.asarray(same_chain, dtype=np.float32) > 0.5) & em
    rel_pos_bin = np.where(same_chain_b, rel_pos_same, 2 * max_rel_pos)
    rel_onehot = np.zeros((l_q, k_tot, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(l_q), np.arange(k_tot), indexing="ij")
    rel_onehot[ii, kk, rel_pos_bin] = em_f

    is_recip = ((np.asarray(rev_edge_slot, dtype=np.int64) >= 0) & em & same_chain_b).astype(np.float32)
    same_chain_f = same_chain_b.astype(np.float32)
    scalars = np.stack([h3d_f, is_recip, same_chain_f], axis=-1).astype(np.float32)

    edge_in = np.concatenate([rbf, se3_feat, rel_onehot, scalars], axis=-1).astype(np.float32)
    return torsions, edge_in


def compute_evo_v2_edge_features_numpy(
    nbr_idx: np.ndarray,  # [L, K] int
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
    apc_mi_val: np.ndarray,  # [L, K] float32
    is_local_seq: np.ndarray,  # [L, K] float32
    *,
    max_rel_pos: int = 32,
) -> np.ndarray:
    """Pure-NumPy lightweight fp32 evolutionary edges `[L, K, 69]` matching `compute_evo_v2_edge_features_torch`."""
    seq_len, k = nbr_idx.shape
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)
    safe_j = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))

    n_pos_bins = 2 * max_rel_pos + 1
    rel_pos = np.clip(safe_j - np.arange(seq_len, dtype=np.int64)[:, None], -max_rel_pos, max_rel_pos) + max_rel_pos
    rel_onehot = np.zeros((seq_len, k, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(seq_len), np.arange(k), indexing="ij")
    rel_onehot[ii, kk, rel_pos] = em_f

    apc_clean = np.where(em, np.asarray(apc_mi_val, dtype=np.float32), np.float32(0.0))
    has_apc = ((apc_clean > 0.0) & em).astype(np.float32)
    local_f = np.where(em, np.asarray(is_local_seq, dtype=np.float32), np.float32(0.0))
    is_recip = ((np.asarray(rev_edge_slot, dtype=np.int64) >= 0) & em).astype(np.float32)
    scalars = np.stack([apc_clean, has_apc, local_f, is_recip], axis=-1).astype(np.float32)
    return np.concatenate([rel_onehot, scalars], axis=-1).astype(np.float32)


def _infer_single_pvvep02_struct3d_member_numpy(
    member: PvvepMemberView,
    hdr: Pvvep02Header,
    node_in: np.ndarray,  # [N, 76]
    edge_in: np.ndarray,  # [L_q, K_tot, 483]
    query_len: int,
    nbr_idx: np.ndarray,  # [L_q, K_tot]
    edge_mask: np.ndarray,  # [L_q, K_tot] bool
    rev_edge_slot: np.ndarray,  # [L_q, K_tot] int
    same_chain: np.ndarray,  # [L_q, K_tot] float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = member.tensors
    d = hdr.s3d_hidden_dim
    m = hdr.s3d_msg_dim
    ffn = hdr.s3d_ffn_dim
    jh = hdr.s3d_j_head_hidden
    gb = hdr.s3d_global_ctx_bottleneck
    eps = hdr.s3d_ln_eps
    k_q = hdr.s3d_k_neighbors

    n_tot = int(node_in.shape[0])
    l_q = int(query_len)
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)[:, :, None]
    safe_nbr = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(n_tot - 1, 0))
    deg = np.maximum(em.astype(np.float32).sum(axis=1, keepdims=True), np.float32(1.0))

    h_init = _layer_norm_numpy(
        blis_linear_numpy(node_in, t["node_proj.weight"], t["node_proj.bias"], d, hdr.s3d_node_in_dim),
        t["node_ln.weight"],
        t["node_ln.bias"],
        eps,
    )
    h_partner_tail = h_init[l_q:].copy() if n_tot > l_q else None

    e = (
        _layer_norm_numpy(
            blis_linear_numpy(edge_in * em_f, t["edge_proj.weight"], t["edge_proj.bias"], d, hdr.s3d_edge_in_dim),
            t["edge_ln.weight"],
            t["edge_ln.bias"],
            eps,
        )
        * em_f
    )
    h = h_init

    for l in range(hdr.s3d_num_layers):
        p = f"layers.{l}"
        h_n = _layer_norm_numpy(h, t[f"{p}.norm_node.weight"], t[f"{p}.norm_node.bias"], eps)
        e_n = _layer_norm_numpy(e, t[f"{p}.norm_edge.weight"], t[f"{p}.norm_edge.bias"], eps)

        m_self = blis_linear_numpy(h_n[:l_q], t[f"{p}.w1_self.weight"], t[f"{p}.w1_self.bias"], m, d)[:, None, :]
        m_nbr = blis_linear_numpy(h_n, t[f"{p}.w1_nbr.weight"], None, m, d)[safe_nbr]
        m_edge = blis_linear_numpy(e_n, t[f"{p}.w1_edge.weight"], None, m, d)

        m_mid = _gelu_exact_numpy(
            blis_linear_numpy(_gelu_exact_numpy(m_self + m_nbr + m_edge), t[f"{p}.w2.weight"], t[f"{p}.w2.bias"], m, m)
        )
        m_val = blis_linear_numpy(m_mid, t[f"{p}.w3.weight"], t[f"{p}.w3.bias"], d, m)
        m_gate = _sigmoid_numpy(blis_linear_numpy(m_mid, t[f"{p}.w_gate.weight"], t[f"{p}.w_gate.bias"], d, m))
        dh = ((m_gate * m_val) * em_f).sum(axis=1) / deg
        h_q = (h[:l_q] + dh).astype(np.float32)

        # Partner-isolated Global Context FiLM gate pooled strictly over query nodes [0..L_q)
        g_mean = h_q.mean(axis=0, keepdims=True)
        g_max = h_q.max(axis=0, keepdims=True) if l_q > 0 else np.zeros((1, d), dtype=np.float32)
        ctx = np.concatenate([g_mean, g_max], axis=-1)
        gc1 = blis_linear_numpy(ctx, t[f"{p}.global_ctx.fc1.weight"], t[f"{p}.global_ctx.fc1.bias"], gb, d * 2)
        gc1 = _gelu_exact_numpy(_layer_norm_numpy(gc1, t[f"{p}.global_ctx.ln.weight"], t[f"{p}.global_ctx.ln.bias"], eps))
        gc2 = blis_linear_numpy(gc1, t[f"{p}.global_ctx.fc2.weight"], t[f"{p}.global_ctx.fc2.bias"], d * 2, gb)
        gamma_raw, beta = gc2[:, :d], gc2[:, d:]
        h_q = (h_q * (2.0 * _sigmoid_numpy(gamma_raw)) + beta).astype(np.float32)

        # Query node FFN
        h_ffn = _layer_norm_numpy(h_q, t[f"{p}.norm_ffn.weight"], t[f"{p}.norm_ffn.bias"], eps)
        h_ffn = _gelu_exact_numpy(blis_linear_numpy(h_ffn, t[f"{p}.ffn1.weight"], t[f"{p}.ffn1.bias"], ffn, d))
        h_ffn = blis_linear_numpy(h_ffn, t[f"{p}.ffn2.weight"], t[f"{p}.ffn2.bias"], d, ffn)
        h_q = (h_q + h_ffn).astype(np.float32)

        # Recombine updated query nodes with static partner embeddings BEFORE edge update
        h = np.concatenate([h_q, h_partner_tail], axis=0) if h_partner_tail is not None else h_q

        # Factored edge update (refreshed query nodes + static partner nodes)
        h_en = _layer_norm_numpy(h, t[f"{p}.norm_edge_node.weight"], t[f"{p}.norm_edge_node.bias"], eps)
        e_self = blis_linear_numpy(h_en[:l_q], t[f"{p}.e1_self.weight"], t[f"{p}.e1_self.bias"], m, d)[:, None, :]
        e_nbr = blis_linear_numpy(h_en, t[f"{p}.e1_nbr.weight"], None, m, d)[safe_nbr]
        e_edge = blis_linear_numpy(e_n, t[f"{p}.e1_edge.weight"], None, m, d)
        de = blis_linear_numpy(_gelu_exact_numpy(e_self + e_nbr + e_edge), t[f"{p}.e2.weight"], t[f"{p}.e2.bias"], d, m)
        e = ((e + de) * em_f).astype(np.float32)

    h_out_q = _layer_norm_numpy(h[:l_q], t["out_node_ln.weight"], t["out_node_ln.bias"], eps)
    e_out = _layer_norm_numpy(e, t["out_edge_ln.weight"], t["out_edge_ln.bias"], eps) * em_f

    nbr_q, q_edge_mask, rev_q = quarantine_struct3d_query_edges_numpy(
        nbr_idx=nbr_idx,
        edge_mask=em,
        rev_edge_slot=rev_edge_slot,
        same_chain=same_chain,
        query_len=l_q,
        k_query=k_q,
    )
    e_out_q = e_out[:, :k_q] * q_edge_mask.astype(np.float32)[:, :, None]

    h_raw = blis_linear_numpy(h_out_q, t["head_h.weight"], t["head_h.bias"], NUM_AA_CHANNELS, d)
    h_i = (h_raw - h_raw.mean(axis=-1, keepdims=True)).astype(np.float32)

    j_mid = _gelu_exact_numpy(blis_linear_numpy(e_out_q, t["head_j1.weight"], t["head_j1.bias"], jh, d))
    j_raw = blis_linear_numpy(j_mid, t["head_j2.weight"], t["head_j2.bias"], NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh)
    j_ij = _symmetrize_and_gauge_j_numpy(
        j_raw.reshape(l_q, k_q, NUM_AA_CHANNELS, NUM_AA_CHANNELS), nbr_q, q_edge_mask, rev_q
    )

    indel_hmm = blis_linear_numpy(
        h_out_q, t["head_indel_hmm.weight"], t["head_indel_hmm.bias"], NUM_INDEL_HMM_CHANNELS, d
    ).astype(np.float32)
    ins_aa = blis_linear_numpy(h_out_q, t["head_ins_aa.weight"], t["head_ins_aa.bias"], NUM_AA_CHANNELS, d).astype(
        np.float32
    )
    return h_i, j_ij, indel_hmm, ins_aa


def _compute_active_tier_neff_numpy(node_feat: np.ndarray) -> tuple[np.ndarray, float]:
    """Single source of truth for active-tier `N_eff` in pure NumPy (`INV-V21-NEFF-PARITY`)."""
    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len = int(nf32.shape[0])
    has_col = nf32[:, 71] > 0.5
    raw_log = np.where(has_col, np.clip(nf32[:, 66], np.float32(0.0), np.float32(2.0)), np.float32(0.0))
    neff_col = np.where(has_col, np.expm1(np.float32(6.0) * raw_log), np.float32(0.0)).astype(np.float32)
    neff_prot = float(np.max(neff_col)) if seq_len > 0 else 0.0
    return neff_col, neff_prot


def _compute_evo_pssm_skip_numpy(
    node_feat: np.ndarray,  # [L, 119]
    t: dict[str, np.ndarray],
    hdr: Pvvep02Header,
    neff_col: np.ndarray | None = None,
) -> np.ndarray:
    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len = int(nf32.shape[0])
    shells = nf32[:, : NUM_PHYLO_SHELLS * NUM_AA_CHANNELS].reshape(seq_len, NUM_PHYLO_SHELLS, NUM_AA_CHANNELS)
    shell_present = nf32[:, 60:63] > 0.5
    any_shell = shell_present.any(axis=-1)
    has_col = nf32[:, 71] > 0.5
    active = (has_col & any_shell).astype(np.float32)[:, None]

    shell_logits = np.broadcast_to(t["pssm_shell_logits"].astype(np.float32)[None, :], (seq_len, NUM_PHYLO_SHELLS))
    masked_logits = np.where(shell_present, shell_logits, np.float32(-1.0e9))
    max_l = masked_logits.max(axis=-1, keepdims=True)
    ex = np.exp((masked_logits - max_l).astype(np.float32))
    w_sh = (ex / ex.sum(axis=-1, keepdims=True)) * shell_present.astype(np.float32)
    w_sh = w_sh / np.maximum(w_sh.sum(axis=-1, keepdims=True), np.float32(1.0e-8))

    p_bar = np.maximum((shells * w_sh[:, :, None]).sum(axis=1), np.float32(0.0))
    p_sum = p_bar.sum(axis=-1, keepdims=True)
    p_norm = np.where(p_sum > 1.0e-6, p_bar / np.maximum(p_sum, np.float32(1.0e-6)), np.float32(1.0 / NUM_AA_CHANNELS))
    if hdr.evo_use_pssm_blosum:
        if neff_col is None:
            neff_col, _ = _compute_active_tier_neff_numpy(nf32)
        k_blosum = np.float32(hdr.evo_pssm_blosum_k)
        lam = (k_blosum / (neff_col.astype(np.float32) + k_blosum))[:, None].astype(np.float32)
        b_logits = t["pssm_blosum_logits"].astype(np.float32)
        b_max = b_logits.max(axis=-1, keepdims=True)
        b_exp = np.exp((b_logits - b_max).astype(np.float32))
        s_mat = (b_exp / b_exp.sum(axis=-1, keepdims=True)).astype(np.float32)
        p_smooth = ((np.float32(1.0) - lam) * p_norm + lam * (p_norm @ s_mat)).astype(np.float32)
    elif hdr.evo_use_ctmc_prior:
        if neff_col is None:
            neff_col, _ = _compute_active_tier_neff_numpy(nf32)
        gap_frac = np.clip(nf32[:, 69], np.float32(0.0), np.float32(1.0))
        neff_site = neff_col.astype(np.float32) * (np.float32(1.0) - gap_frac)
        k_ctmc = np.float32(hdr.evo_ctmc_k)
        t_i = (k_ctmc / (neff_site + k_ctmc)).astype(np.float32)
        v_mat = t["ctmc_v"].astype(np.float32)
        lam = t["ctmc_lambda"].astype(np.float32)
        pi = np.maximum(t["ctmc_pi"].astype(np.float32), np.float32(1.0e-6))
        pi_sqrt = np.sqrt(pi).astype(np.float32)
        pi_inv_sqrt = (np.float32(1.0) / pi_sqrt).astype(np.float32)
        x_tilde = (p_norm * pi_inv_sqrt[None, :]) @ v_mat
        e_t = np.exp(t_i[:, None] * lam[None, :]).astype(np.float32)
        p_smooth = np.maximum(((x_tilde * e_t) @ v_mat.T) * pi_sqrt[None, :], np.float32(0.0)).astype(np.float32)
    else:
        p_smooth = p_norm
    log_p = np.log(p_smooth + np.float32(hdr.evo_pssm_skip_eps)).astype(np.float32)
    log_p_centered = log_p - log_p.mean(axis=-1, keepdims=True)

    gate_in = np.concatenate([nf32[:, 63:68], nf32[:, 69:70]], axis=-1)
    g1 = _gelu_exact_numpy(
        blis_linear_numpy(
            gate_in, t["pssm_gate_fc1.weight"], t["pssm_gate_fc1.bias"], hdr.evo_pssm_skip_hidden, PVVEP02_EVO_SKIP_GATE_IN_DIM
        )
    )
    g2 = blis_linear_numpy(g1, t["pssm_gate_fc2.weight"], t["pssm_gate_fc2.bias"], 1, hdr.evo_pssm_skip_hidden)
    gate = np.float32(hdr.evo_pssm_skip_max_scale) * _sigmoid_numpy(g2)
    return ((gate * log_p_centered) * active).astype(np.float32)


def _compute_evo_clade_skip_numpy(
    node_feat: np.ndarray,  # [L, 119]
    t: dict[str, np.ndarray],
    hdr: Pvvep02Header,
) -> np.ndarray:
    nf32 = np.asarray(node_feat, dtype=np.float32)
    has_col = nf32[:, 71] > 0.5
    c_jump = nf32[:, 73:93]
    c_depth = nf32[:, 93:113]
    has_jump = np.abs(c_jump).sum(axis=-1) > 1.0e-6
    has_depth = np.abs(c_depth).sum(axis=-1) > 1.0e-6
    active_j = (has_col & has_jump).astype(np.float32)[:, None]
    active_d = (has_col & has_depth).astype(np.float32)[:, None]

    jump_centered = (c_jump - c_jump.mean(axis=-1, keepdims=True)) * active_j
    depth_centered = (c_depth - c_depth.mean(axis=-1, keepdims=True)) * active_d

    gate_in = np.concatenate([nf32[:, 63:68], nf32[:, 69:70]], axis=-1)
    g1 = _gelu_exact_numpy(
        blis_linear_numpy(
            gate_in,
            t["clade_gate_fc1.weight"],
            t["clade_gate_fc1.bias"],
            hdr.evo_clade_skip_hidden,
            PVVEP02_EVO_SKIP_GATE_IN_DIM,
        )
    )
    g2 = blis_linear_numpy(g1, t["clade_gate_fc2.weight"], t["clade_gate_fc2.bias"], 2, hdr.evo_clade_skip_hidden)
    gates = np.float32(hdr.evo_clade_skip_max_scale) * np.tanh(g2).astype(np.float32)
    return (gates[:, 0:1] * jump_centered + gates[:, 1:2] * depth_centered).astype(np.float32)


def _compute_evo_gemme_skip_numpy(
    node_feat: np.ndarray,  # [L, 159]
    t: dict[str, np.ndarray],
    hdr: Pvvep02Header,
) -> np.ndarray:
    nf32 = np.asarray(node_feat, dtype=np.float32)
    has_col = nf32[:, 71] > 0.5
    e_epi = nf32[:, 119:139]
    e_ind = nf32[:, 139:159]
    has_epi = np.abs(e_epi).sum(axis=-1) > 1.0e-6
    has_ind = np.abs(e_ind).sum(axis=-1) > 1.0e-6
    active_epi = (has_col & has_epi).astype(np.float32)[:, None]
    active_ind = (has_col & has_ind).astype(np.float32)[:, None]

    epi_centered = (e_epi - e_epi.mean(axis=-1, keepdims=True)) * active_epi
    ind_centered = (e_ind - e_ind.mean(axis=-1, keepdims=True)) * active_ind

    gate_in = np.concatenate([nf32[:, 63:68], nf32[:, 69:70]], axis=-1)
    g1 = _gelu_exact_numpy(
        blis_linear_numpy(
            gate_in,
            t["gemme_gate_fc1.weight"],
            t["gemme_gate_fc1.bias"],
            hdr.evo_gemme_skip_hidden,
            PVVEP02_EVO_SKIP_GATE_IN_DIM,
        )
    )
    g2 = blis_linear_numpy(g1, t["gemme_gate_fc2.weight"], t["gemme_gate_fc2.bias"], 2, hdr.evo_gemme_skip_hidden)
    gates = np.float32(hdr.evo_gemme_skip_max_scale) * _sigmoid_numpy(g2).astype(np.float32)
    return (gates[:, 0:1] * epi_centered + gates[:, 1:2] * ind_centered).astype(np.float32)


def _reconstruct_low_rank_j_numpy(
    j_mid: np.ndarray,  # [L, K, jh]
    t: dict[str, np.ndarray],
    hdr: Pvvep02Header,
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
) -> np.ndarray:
    """Exact pure-NumPy low-rank bilinear coupling reconstruction `[L, K, 20, 20]`."""
    seq_len, k, jh = j_mid.shape
    r = int(hdr.evo_j_low_rank)
    sym_dim = (r * (r + 1)) // 2
    anti_dim = (r * (r - 1)) // 2
    j_out = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)

    i_grid = np.arange(seq_len, dtype=np.int64)[:, None]
    nbr_i64 = np.asarray(nbr_idx, dtype=np.int64)
    rev_i64 = np.asarray(rev_edge_slot, dtype=np.int64)
    canon_mask = edge_mask & (rev_i64 >= 0) & (i_grid < nbr_i64)
    i_idx, s_fwd = np.nonzero(canon_mask)
    if i_idx.size == 0:
        return j_out

    j_idx = nbr_i64[i_idx, s_fwd]
    s_rev = rev_i64[i_idx, s_fwd]
    u_fwd = j_mid[i_idx, s_fwd]
    u_rev = j_mid[j_idx, s_rev]
    u_plus = (np.float32(0.5) * (u_fwd + u_rev)).astype(np.float32)
    c_sym = blis_linear_numpy(u_plus, t["head_c_sym.weight"], t["head_c_sym.bias"], sym_dim, jh)

    c_p = np.zeros((i_idx.size, r, r), dtype=np.float32)
    sym_r, sym_c = np.triu_indices(r, k=0)
    c_p[:, sym_r, sym_c] = c_sym
    c_p[:, sym_c, sym_r] = c_sym

    if anti_dim > 0:
        u_minus = (np.float32(0.5) * (u_fwd - u_rev)).astype(np.float32)
        c_anti = blis_linear_numpy(u_minus, t["head_c_anti.weight"], None, anti_dim, jh)
        anti_r, anti_c = np.triu_indices(r, k=1)
        c_p[:, anti_r, anti_c] += c_anti
        c_p[:, anti_c, anti_r] -= c_anti

    u_dc = t["j_u_dc"].astype(np.float32)  # [20, r]
    j_p = np.matmul(np.matmul(u_dc[None, :, :], c_p), u_dc.T[None, :, :]).astype(np.float32)
    j_out[i_idx, s_fwd] = j_p
    j_out[j_idx, s_rev] = np.transpose(j_p, (0, 2, 1))
    return j_out


def _infer_single_pvvep02_evo_member_numpy(
    member: PvvepMemberView,
    hdr: Pvvep02Header,
    node_feat: np.ndarray,  # [L, 119]
    edge_in: np.ndarray,  # [L, K, 69]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = member.tensors
    d = hdr.evo_hidden_dim
    m = hdr.evo_msg_dim
    ffn = hdr.evo_ffn_dim
    jh = hdr.evo_j_head_hidden
    gb = hdr.evo_global_ctx_bottleneck
    eps = hdr.evo_ln_eps
    seq_len, k = nbr_idx.shape
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)[:, :, None]
    safe_nbr = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))
    deg = np.maximum(em.astype(np.float32).sum(axis=1, keepdims=True), np.float32(1.0))

    h = _layer_norm_numpy(
        blis_linear_numpy(node_feat, t["node_proj.weight"], t["node_proj.bias"], d, hdr.evo_node_in_dim),
        t["node_ln.weight"],
        t["node_ln.bias"],
        eps,
    )
    e = (
        _layer_norm_numpy(
            blis_linear_numpy(edge_in, t["edge_proj.weight"], t["edge_proj.bias"], d, hdr.evo_edge_in_dim),
            t["edge_ln.weight"],
            t["edge_ln.bias"],
            eps,
        )
        * em_f
    )

    for l in range(hdr.evo_num_layers):
        p = f"layers.{l}"
        h_n = _layer_norm_numpy(h, t[f"{p}.norm_node.weight"], t[f"{p}.norm_node.bias"], eps)
        e_n = _layer_norm_numpy(e, t[f"{p}.norm_edge.weight"], t[f"{p}.norm_edge.bias"], eps)

        m_self = blis_linear_numpy(h_n, t[f"{p}.w1_self.weight"], t[f"{p}.w1_self.bias"], m, d)[:, None, :]
        m_nbr = blis_linear_numpy(h_n, t[f"{p}.w1_nbr.weight"], None, m, d)[safe_nbr]
        m_edge = blis_linear_numpy(e_n, t[f"{p}.w1_edge.weight"], None, m, d)

        m_mid = _gelu_exact_numpy(
            blis_linear_numpy(_gelu_exact_numpy(m_self + m_nbr + m_edge), t[f"{p}.w2.weight"], t[f"{p}.w2.bias"], m, m)
        )
        m_val = blis_linear_numpy(m_mid, t[f"{p}.w3.weight"], t[f"{p}.w3.bias"], d, m)
        m_gate = _sigmoid_numpy(blis_linear_numpy(m_mid, t[f"{p}.w_gate.weight"], t[f"{p}.w_gate.bias"], d, m))
        dh = ((m_gate * m_val) * em_f).sum(axis=1) / deg
        h = (h + dh).astype(np.float32)

        g_mean = h.mean(axis=0, keepdims=True)
        g_max = h.max(axis=0, keepdims=True) if seq_len > 0 else np.zeros((1, d), dtype=np.float32)
        ctx = np.concatenate([g_mean, g_max], axis=-1)
        gc1 = blis_linear_numpy(ctx, t[f"{p}.global_ctx.fc1.weight"], t[f"{p}.global_ctx.fc1.bias"], gb, d * 2)
        gc1 = _gelu_exact_numpy(_layer_norm_numpy(gc1, t[f"{p}.global_ctx.ln.weight"], t[f"{p}.global_ctx.ln.bias"], eps))
        gc2 = blis_linear_numpy(gc1, t[f"{p}.global_ctx.fc2.weight"], t[f"{p}.global_ctx.fc2.bias"], d * 2, gb)
        gamma_raw, beta = gc2[:, :d], gc2[:, d:]
        h = (h * (2.0 * _sigmoid_numpy(gamma_raw)) + beta).astype(np.float32)

        h_ffn = _layer_norm_numpy(h, t[f"{p}.norm_ffn.weight"], t[f"{p}.norm_ffn.bias"], eps)
        h_ffn = _gelu_exact_numpy(blis_linear_numpy(h_ffn, t[f"{p}.ffn1.weight"], t[f"{p}.ffn1.bias"], ffn, d))
        h_ffn = blis_linear_numpy(h_ffn, t[f"{p}.ffn2.weight"], t[f"{p}.ffn2.bias"], d, ffn)
        h = (h + h_ffn).astype(np.float32)

        h_en = _layer_norm_numpy(h, t[f"{p}.norm_edge_node.weight"], t[f"{p}.norm_edge_node.bias"], eps)
        e_self = blis_linear_numpy(h_en, t[f"{p}.e1_self.weight"], t[f"{p}.e1_self.bias"], m, d)[:, None, :]
        e_nbr = blis_linear_numpy(h_en, t[f"{p}.e1_nbr.weight"], None, m, d)[safe_nbr]
        e_edge = blis_linear_numpy(e_n, t[f"{p}.e1_edge.weight"], None, m, d)
        de = blis_linear_numpy(_gelu_exact_numpy(e_self + e_nbr + e_edge), t[f"{p}.e2.weight"], t[f"{p}.e2.bias"], d, m)
        e = ((e + de) * em_f).astype(np.float32)

    h_out = _layer_norm_numpy(h, t["out_node_ln.weight"], t["out_node_ln.bias"], eps)
    e_out = _layer_norm_numpy(e, t["out_edge_ln.weight"], t["out_edge_ln.bias"], eps) * em_f

    neff_col: np.ndarray | None = None
    neff_prot = 0.0
    if hdr.evo_use_pssm_blosum or hdr.evo_use_ctmc_prior or hdr.evo_use_js_shrink:
        neff_col, neff_prot = _compute_active_tier_neff_numpy(node_feat)

    h_raw = blis_linear_numpy(h_out, t["head_h.weight"], t["head_h.bias"], NUM_AA_CHANNELS, d)
    if hdr.evo_use_pssm_skip:
        h_raw = (h_raw + _compute_evo_pssm_skip_numpy(node_feat, t, hdr, neff_col=neff_col)).astype(np.float32)
    if hdr.evo_use_clade_skip:
        h_raw = (h_raw + _compute_evo_clade_skip_numpy(node_feat, t, hdr)).astype(np.float32)
    if hdr.evo_use_gemme_wtfree:
        h_raw = (h_raw + _compute_evo_gemme_skip_numpy(node_feat, t, hdr)).astype(np.float32)
    h_i = (h_raw - h_raw.mean(axis=-1, keepdims=True)).astype(np.float32)

    j_mid = _gelu_exact_numpy(blis_linear_numpy(e_out, t["head_j1.weight"], t["head_j1.bias"], jh, d))
    if hdr.evo_use_low_rank_j:
        j_ij = _reconstruct_low_rank_j_numpy(j_mid, t, hdr, nbr_idx, em, rev_edge_slot)
    else:
        j_raw = blis_linear_numpy(j_mid, t["head_j2.weight"], t["head_j2.bias"], NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh)
        j_ij = _symmetrize_and_gauge_j_numpy(
            j_raw.reshape(seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), nbr_idx, em, rev_edge_slot
        )
    if hdr.evo_use_js_shrink:
        s_j = np.float32(neff_prot / (neff_prot + float(hdr.evo_js_shrink_k)))
        j_ij = (j_ij * s_j).astype(np.float32)

    indel_hmm = blis_linear_numpy(
        h_out, t["head_indel_hmm.weight"], t["head_indel_hmm.bias"], NUM_INDEL_HMM_CHANNELS, d
    ).astype(np.float32)
    ins_aa = blis_linear_numpy(h_out, t["head_ins_aa.weight"], t["head_ins_aa.bias"], NUM_AA_CHANNELS, d).astype(
        np.float32
    )
    return h_i, j_ij, indel_hmm, ins_aa


def numpy_infer_pvvep02_struct3d(
    model: MmapPvvep02Model,
    sample: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch multi-member `PVVEP02` Struct3d inference.

    Returns `(h_i [L_q, 20], J_ij [L_q, K_q, 20, 20], indel_hmm_logits [L_q, 4], ins_aa_logits [L_q, 20])`.
    """
    hdr = model.header
    if hdr.num_members_3d == 0 or not model.struct3d_members:
        raise ValueError("PVVEP02 model does not contain Struct3dTowerV2 members")

    torsions, edge_in = compute_struct3d_v2_geom_numpy(
        coord_n_ca_c_o=sample.coord_n_ca_c_o,
        coord_mask=sample.coord_mask,
        torsion_pair_contig=sample.torsion_pair_contig,
        nbr_idx=sample.nbr_idx,
        edge_mask=sample.edge_mask,
        has_3d_edge=sample.has_3d_edge,
        rev_edge_slot=sample.rev_edge_slot,
        same_chain=sample.same_chain,
        num_rbf=hdr.s3d_num_rbf,
        max_rel_pos=hdr.s3d_max_rel_pos,
        rbf_d_min=hdr.s3d_rbf_d_min,
        rbf_d_max=hdr.s3d_rbf_d_max,
    )
    node_in = np.concatenate([np.asarray(sample.base_node_feat, dtype=np.float32), torsions], axis=-1)

    h_acc = None
    j_acc = None
    ind_acc = None
    ins_acc = None
    for member in model.struct3d_members:
        h_m, j_m, ind_m, ins_m = _infer_single_pvvep02_struct3d_member_numpy(
            member=member,
            hdr=hdr,
            node_in=node_in,
            edge_in=edge_in,
            query_len=int(sample.query_len),
            nbr_idx=sample.nbr_idx,
            edge_mask=sample.edge_mask,
            rev_edge_slot=sample.rev_edge_slot,
            same_chain=sample.same_chain,
        )
        if h_acc is None:
            h_acc = h_m.astype(np.float64)
            j_acc = j_m.astype(np.float64)
            ind_acc = ind_m.astype(np.float64)
            ins_acc = ins_m.astype(np.float64)
        else:
            h_acc += h_m
            j_acc += j_m
            ind_acc += ind_m
            ins_acc += ins_m

    inv_m = 1.0 / float(len(model.struct3d_members))
    assert h_acc is not None and j_acc is not None and ind_acc is not None and ins_acc is not None
    return (
        (h_acc * inv_m).astype(np.float32),
        (j_acc * inv_m).astype(np.float32),
        (ind_acc * inv_m).astype(np.float32),
        (ins_acc * inv_m).astype(np.float32),
    )


def numpy_infer_pvvep02_evo(
    model: MmapPvvep02Model,
    sample: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch multi-member `PVVEP02` Evo inference.

    Returns `(h_i [L, 20], J_ij [L, K, 20, 20], indel_hmm_logits [L, 4], ins_aa_logits [L, 20])`.
    """
    hdr = model.header
    if hdr.num_members_evo == 0 or not model.evo_members:
        raise ValueError("PVVEP02 model does not contain EvoTowerV2 members")

    node_feat = np.asarray(sample.node_feat, dtype=np.float32)
    edge_in = compute_evo_v2_edge_features_numpy(
        nbr_idx=sample.nbr_idx,
        edge_mask=sample.edge_mask,
        rev_edge_slot=sample.rev_edge_slot,
        apc_mi_val=sample.apc_mi_val,
        is_local_seq=sample.is_local_seq,
        max_rel_pos=hdr.evo_max_rel_pos,
    )

    h_acc = None
    j_acc = None
    ind_acc = None
    ins_acc = None
    for member in model.evo_members:
        h_m, j_m, ind_m, ins_m = _infer_single_pvvep02_evo_member_numpy(
            member=member,
            hdr=hdr,
            node_feat=node_feat,
            edge_in=edge_in,
            nbr_idx=sample.nbr_idx,
            edge_mask=sample.edge_mask,
            rev_edge_slot=sample.rev_edge_slot,
        )
        if h_acc is None:
            h_acc = h_m.astype(np.float64)
            j_acc = j_m.astype(np.float64)
            ind_acc = ind_m.astype(np.float64)
            ins_acc = ins_m.astype(np.float64)
        else:
            h_acc += h_m
            j_acc += j_m
            ind_acc += ind_m
            ins_acc += ins_m

    inv_m = 1.0 / float(len(model.evo_members))
    assert h_acc is not None and j_acc is not None and ind_acc is not None and ins_acc is not None
    return (
        (h_acc * inv_m).astype(np.float32),
        (j_acc * inv_m).astype(np.float32),
        (ind_acc * inv_m).astype(np.float32),
        (ins_acc * inv_m).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Checkpoint Loading & Atomic PVVEP01 Export (Lazy PyTorch Import Only Here!)
# ---------------------------------------------------------------------------


def _unwrap_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
    """Strips any `torch.compile` `_orig_mod.` prefix for portable serialization."""
    out: dict[str, Any] = {}
    for k, v in sd.items():
        nk = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        nk = nk.replace("._orig_mod.", ".")
        out[nk] = v
    return out


def _is_aux_key(key: str) -> bool:
    return (
        key.startswith("aux_")
        or ".aux_" in key
        or key.startswith("head_aux_")
        or ".head_aux_" in key
    )


def load_checkpoint_weights_for_export(
    ckpt_path: str | Path,
    *,
    use_raw_weights: bool = False,
    expected_arch: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Loads `(model_cfg_dict, fp32_numpy_state_dict)` using authoritative EMA weights unless opted out."""
    import torch

    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    model_cfg = dict(payload["model_config"])
    if expected_arch is not None:
        arch = payload.get("model_arch") or model_cfg.get("model_arch")
        if arch != expected_arch:
            raise ValueError(
                f"Checkpoint {Path(ckpt_path).name} has model_arch={arch!r}, expected {expected_arch!r}"
            )
    if not use_raw_weights and payload.get("ema_state_dict") is not None:
        raw_sd = payload["ema_state_dict"]
    else:
        raw_sd = payload["model_state_dict"]
    unwrapped = _unwrap_state_dict(raw_sd)
    np_sd: dict[str, np.ndarray] = {}
    for k, v in unwrapped.items():
        if _is_aux_key(k):
            continue  # Strictly exclude all 5 training-only privileged auxiliary heads!
        np_sd[k] = v.detach().to(dtype=torch.float32, device="cpu").numpy()
    return model_cfg, np_sd


def _pack_member_into_payload(
    payload: bytearray,
    sd: dict[str, np.ndarray],
    specs: tuple[TensorSpec, ...],
    member_stride: int,
    label: str,
) -> None:
    """Packs one member's inference-only weights in BLIS 64B-aligned layout; strictly forbids `aux_*`."""
    for k in sd:
        if _is_aux_key(k):
            raise ValueError(f"{label} leaked training-only aux tensor {k}")
    member_start = len(payload)
    for spec in specs:
        if spec.name not in sd:
            raise KeyError(f"{label} missing required inference weight '{spec.name}'")
        arr = sd[spec.name]
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{label} weight '{spec.name}' contains non-finite values")
        if spec.packed_linear_shape is not None:
            out_d, in_d = spec.packed_linear_shape
            if arr.shape != (out_d, in_d):
                raise ValueError(f"{label} weight '{spec.name}' shape {arr.shape} != {(out_d, in_d)}")
            packed = pack_linear_blis_packed_weights(arr)
        else:
            if arr.shape != spec.raw_shape:
                raise ValueError(f"{label} tensor '{spec.name}' shape {arr.shape} != {spec.raw_shape}")
            packed = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        raw = packed.tobytes()
        padded_len = align64(len(raw))
        payload.extend(raw)
        if padded_len > len(raw):
            payload.extend(b"\x00" * (padded_len - len(raw)))
    if len(payload) - member_start != member_stride:
        raise AssertionError(f"{label} internal member stride mismatch during export")


def _write_json_atomic(path: str | Path, obj: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".tmp_{p.name}.{os.getpid()}")
    try:
        with open(tmp_p, "wb") as fh:
            fh.write((json.dumps(obj, indent=2) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_p, p)
        _fsync_parent_dir(p)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise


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


# ---------------------------------------------------------------------------
# Atomic PVVEP02 Independent Dual-Tower Export & PyTorch<->NumPy Verification
# ---------------------------------------------------------------------------


def _prepare_evo_export_state_dict(
    sd: dict[str, np.ndarray],
    *,
    use_ctmc_prior: bool,
    j_low_rank: int,
) -> dict[str, np.ndarray]:
    """Derives zero-eigendecomposition CTMC (`fp64`), folded Arm A dense `head_j2`, or Arm B `j_u_dc`."""
    out = dict(sd)

    # 1. Arm A lossless fold: head_j2_sym (210) + head_j2_anti (190, no bias) -> standard dense head_j2 (400)
    if j_low_rank == 0 and ("head_j2_sym.weight" in out) and ("head_j2.weight" not in out):
        w_sym_210 = out["head_j2_sym.weight"].astype(np.float64)  # [210, H_j]
        b_sym_210 = out["head_j2_sym.bias"].astype(np.float64)  # [210]
        w_anti_190 = out["head_j2_anti.weight"].astype(np.float64)  # [190, H_j]
        h_j = int(w_sym_210.shape[1])

        w_sym_full = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS, h_j), dtype=np.float64)
        b_sym_full = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float64)
        sym_r, sym_c = np.triu_indices(NUM_AA_CHANNELS, k=0)
        w_sym_full[sym_r, sym_c, :] = w_sym_210
        w_sym_full[sym_c, sym_r, :] = w_sym_210
        b_sym_full[sym_r, sym_c] = b_sym_210
        b_sym_full[sym_c, sym_r] = b_sym_210

        w_sym_dc = w_sym_full - w_sym_full.mean(axis=1, keepdims=True)
        w_sym_dc = w_sym_dc - w_sym_dc.mean(axis=0, keepdims=True)
        b_sym_dc = b_sym_full - b_sym_full.mean(axis=1, keepdims=True)
        b_sym_dc = b_sym_dc - b_sym_dc.mean(axis=0, keepdims=True)

        w_anti_full = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS, h_j), dtype=np.float64)
        anti_r, anti_c = np.triu_indices(NUM_AA_CHANNELS, k=1)
        w_anti_full[anti_r, anti_c, :] = w_anti_190
        w_anti_full[anti_c, anti_r, :] = -w_anti_190
        w_anti_dc = w_anti_full - w_anti_full.mean(axis=1, keepdims=True)
        w_anti_dc = w_anti_dc - w_anti_dc.mean(axis=0, keepdims=True)

        out["head_j2.weight"] = (w_sym_dc + w_anti_dc).reshape(NUM_AA_CHANNELS * NUM_AA_CHANNELS, h_j).astype(np.float32)
        out["head_j2.bias"] = b_sym_dc.reshape(NUM_AA_CHANNELS * NUM_AA_CHANNELS).astype(np.float32)

    # 2. Arm B low-rank: center shared AA factors U_dc = U - mean_row(U) in fp64 -> fp32
    if j_low_rank > 0 and ("j_u" in out) and ("j_u_dc" not in out):
        u_raw = out["j_u"].astype(np.float64)
        out["j_u_dc"] = (u_raw - u_raw.mean(axis=0, keepdims=True)).astype(np.float32)

    # 3. Reversible CTMC: fp64 eigendecomposition M = D^{1/2} Q D^{-1/2} = V diag(lambda) V^T -> (ctmc_v, ctmc_lambda, ctmc_pi)
    if use_ctmc_prior and ("ctmc_v" not in out):
        pi_logits = out["ctmc_pi_logits"].astype(np.float64)
        pi_logits = pi_logits - float(np.max(pi_logits))
        pi = np.exp(pi_logits)
        pi = pi / float(np.sum(pi))
        pi = np.maximum(pi, 1.0e-6)
        pi = pi / float(np.sum(pi))

        s_raw = out["ctmc_s_raw_sym"].astype(np.float64)
        s_pos = np.maximum(np.log1p(np.exp(-np.abs(s_raw))) + np.maximum(s_raw, 0.0), 1.0e-6)
        s_mat = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float64)
        triu_r, triu_c = np.triu_indices(NUM_AA_CHANNELS, k=1)
        s_mat[triu_r, triu_c] = s_pos
        s_mat[triu_c, triu_r] = s_pos

        q_off = s_mat * pi[None, :]
        q_diag = -q_off.sum(axis=1)
        rate = max(-float(np.sum(pi * q_diag)), 1.0e-6)
        sqrt_pi = np.sqrt(pi)
        m_mat = (sqrt_pi[:, None] * s_mat * sqrt_pi[None, :]) / rate
        np.fill_diagonal(m_mat, q_diag / rate)
        m_mat = 0.5 * (m_mat + m_mat.T)

        eigvals, eigvecs = np.linalg.eigh(m_mat)
        eigvals = np.minimum(eigvals, 0.0)
        out["ctmc_v"] = eigvecs.astype(np.float32)
        out["ctmc_lambda"] = eigvals.astype(np.float32)
        out["ctmc_pi"] = pi.astype(np.float32)

    return out


def _parse_pvvep02_fusion_mode(fusion_mode: str | int) -> int:
    if isinstance(fusion_mode, int) and not isinstance(fusion_mode, bool):
        if fusion_mode in (
            PVVEP02_FUSION_GLOBAL,
            PVVEP02_FUSION_PER_RESIDUE_CONVEX,
            PVVEP02_FUSION_C3D_GATED_ADDITIVE,
            PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS,
        ):
            return fusion_mode
        raise ValueError(f"Unsupported PVVEP02 fusion_mode code {fusion_mode}")
    mode_s = str(fusion_mode).strip().lower()
    if mode_s == "global":
        return PVVEP02_FUSION_GLOBAL
    if mode_s == "per_residue_convex":
        return PVVEP02_FUSION_PER_RESIDUE_CONVEX
    if mode_s == "c3d_gated_additive":
        return PVVEP02_FUSION_C3D_GATED_ADDITIVE
    if mode_s == "c3d_gated_additive_cons":
        return PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS
    raise ValueError(
        f"Unsupported PVVEP02 fusion_mode {fusion_mode!r} "
        "(expected 'global', 'per_residue_convex', 'c3d_gated_additive', or 'c3d_gated_additive_cons')"
    )


def _make_synthetic_helix(n: int, *, x_shift: float = 0.0, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coords = np.zeros((n, 4, 3), dtype=np.float32)
    for i in range(n):
        t = float(i) * 0.55
        cx = math.cos(t) * 2.3 + x_shift
        cy = math.sin(t) * 2.3
        cz = float(i) * 1.5
        coords[i, 0] = [cx, cy, cz]
        coords[i, 1] = [cx + 1.45, cy, cz + 0.1]
        coords[i, 2] = [cx + 2.1, cy + 1.2, cz + 0.7]
        coords[i, 3] = [cx + 2.1, cy + 2.4, cz + 0.7]
    coords += rng.normal(0.0, 0.05, size=coords.shape).astype(np.float32)
    return coords


def _build_synthetic_pvvep02_struct3d_sample(ref_cfg: dict[str, Any]) -> Any:
    """Builds a deterministic synthetic `Struct3dV2SampleRecord` with partners & cofactors for parity checks."""
    from .constants import AuxPresenceFlags, MAX_HOMOLOGS, NUM_AUX_CONT_CHANNELS, NUM_KINGDOM_RATE_CHANNELS, NUM_PVTOPO_STATES, UNKNOWN_OR_GAP_AA_U8
    from .features import build_dual_graph_numpy
    from .model_v2 import (
        STRUCT3D_V2_BASE_NODE_DIM,
        Struct3dTowerV2Config,
        Struct3dV2SampleRecord,
        _compute_query_to_partner_knn,
    )

    cfg = Struct3dTowerV2Config.from_dict(ref_cfg)
    l_q = max(40, int(cfg.k_neighbors) + 6)
    p_len = min(12, int(cfg.max_partner_nodes)) if (cfg.partner_k_neighbors > 0 and cfg.max_partner_nodes > 0) else 0
    n_tot = l_q + p_len

    q_coords = _make_synthetic_helix(l_q, x_shift=0.0, seed=101)
    q_cmask = np.ones(l_q, dtype=np.bool_)
    if p_len > 0:
        p_coords = _make_synthetic_helix(p_len, x_shift=6.5, seed=202)
        p_cmask = np.ones(p_len, dtype=np.bool_)
        all_coords = np.concatenate([q_coords, p_coords], axis=0)
        all_cmask = np.concatenate([q_cmask, p_cmask], axis=0)
    else:
        p_coords = np.zeros((0, 4, 3), dtype=np.float32)
        p_cmask = np.zeros((0,), dtype=np.bool_)
        all_coords = q_coords
        all_cmask = q_cmask

    rng = np.random.default_rng(777)
    base_node = np.zeros((n_tot, cfg.base_node_dim), dtype=np.float32)
    # Populated query features: DSSP/3Di, HSE, modality, coord_mask, positional, cofactors, closure/SS
    rows = np.arange(l_q)
    base_node[rows, rng.integers(0, 4, size=l_q)] = 1.0
    base_node[rows, 4 + rng.integers(0, 21, size=l_q)] = 1.0
    base_node[:l_q, 26:28] = rng.uniform(0.1, 0.9, size=(l_q, 2)).astype(np.float32)
    base_node[:l_q, 31] = 1.0  # EXPERIMENTAL
    base_node[:l_q, 33] = 0.45
    base_node[:l_q, 34] = 1.0  # coord_mask
    pos = np.arange(l_q, dtype=np.float32)
    dist_c = np.float32(l_q - 1) - pos
    base_node[:l_q, 35] = np.exp(-pos / 10.0)
    base_node[:l_q, 36] = np.exp(-pos / 40.0)
    base_node[:l_q, 37] = np.exp(-dist_c / 10.0)
    base_node[:l_q, 38] = np.exp(-dist_c / 40.0)
    base_node[:l_q, 39] = pos / np.float32(l_q - 1)
    base_node[:l_q, 40] = np.float32(math.log1p(l_q) / 8.0)
    # Non-zero cofactor pocket channels on subset of residues
    base_node[:8, 41] = 1.0
    base_node[:8, 42] = 1.0
    base_node[:8, 51:53] = 0.65
    # Non-zero closure_3d + SS class + ca_bridge_valid
    base_node[:l_q, 53:58] = rng.uniform(0.1, 0.8, size=(l_q, 5)).astype(np.float32)
    base_node[rows, 58 + (rows % 7)] = 1.0
    base_node[:l_q, 65] = 1.0
    base_node[:l_q, 66] = 0.0
    if p_len > 0:
        base_node[l_q:, 34] = 1.0
        base_node[l_q:, 66] = 1.0
    if cfg.use_gnm_dynamics:
        raw_gnm = np.empty((l_q, 3), dtype=np.float32)
        raw_gnm[:, 0] = rng.uniform(0.1, 4.0, size=l_q).astype(np.float32)
        raw_gnm[:, 1] = rng.uniform(2.0, 20.0, size=l_q).astype(np.float32)
        raw_gnm[:, 2] = rng.uniform(0.2, 3.0, size=l_q).astype(np.float32)
        raw_gnm[-1, :] = 0.0  # exercise per-site GNM abstention (`gnm[1] <= 0.0`)
        base_node[:l_q, 67:71] = encode_struct3d_v3_gnm_block_numpy(raw_gnm, q_cmask, has_gnm_flag=True)

    torsion_pair_contig = np.zeros(max(n_tot - 1, 0), dtype=np.bool_)
    torsion_pair_contig[: l_q - 1] = True
    if p_len >= 2:
        # Leave seam (l_q - 1) False AND introduce a partner chain break halfway through
        torsion_pair_contig[l_q : l_q + p_len - 1] = True
        if p_len >= 4:
            torsion_pair_contig[l_q + (p_len // 2) - 1] = False

    gcfg = DualGraphConfig.for_k(k_neighbors=cfg.k_neighbors, num_rbf=cfg.num_rbf, max_rel_pos=cfg.max_rel_pos)
    nbr_q, mask_q, h3d_q, rev_q, _ = build_dual_graph_numpy(
        seq_len=l_q,
        regime=ModalityRegime.STRUCT_3D_ONLY,
        ca_coords=q_coords[:, 1, :],
        coord_mask=q_cmask,
        apc_csr=None,
        crop_start=0,
        graph_cfg=gcfg,
    )
    k_q = int(cfg.k_neighbors)
    k_p = int(cfg.partner_k_neighbors)
    k_tot = k_q + k_p
    nbr_idx = np.zeros((l_q, k_tot), dtype=np.int32)
    edge_mask = np.zeros((l_q, k_tot), dtype=np.bool_)
    has_3d_edge = np.zeros((l_q, k_tot), dtype=np.bool_)
    rev_edge_slot = np.full((l_q, k_tot), -1, dtype=np.int16)
    same_chain = np.zeros((l_q, k_tot), dtype=np.float32)
    nbr_idx[:, :k_q] = nbr_q
    edge_mask[:, :k_q] = mask_q
    has_3d_edge[:, :k_q] = h3d_q
    rev_edge_slot[:, :k_q] = rev_q
    same_chain[:, :k_q] = mask_q.astype(np.float32)
    if k_p > 0 and p_len > 0:
        p_nbr, p_mask = _compute_query_to_partner_knn(
            query_ca=q_coords[:, 1, :],
            query_cmask=q_cmask,
            partner_ca=p_coords[:, 1, :],
            partner_cmask=p_cmask,
            partner_k=k_p,
            cutoff_angstrom=cfg.partner_cutoff_angstrom,
            partner_offset_idx=l_q,
        )
        nbr_idx[:, k_q:] = p_nbr
        edge_mask[:, k_q:] = p_mask
        has_3d_edge[:, k_q:] = p_mask

    aa_u8 = (np.arange(l_q, dtype=np.uint8) * 3) % NUM_AA_CHANNELS
    return Struct3dV2SampleRecord(
        accession="synthetic_pvvep02_struct3d",
        stratum=1,
        aux_flags=int(AuxPresenceFlags.HAS_3D_COORDS | AuxPresenceFlags.HAS_PARTNER_3D | AuxPresenceFlags.HAS_COFACTOR_3D),
        has_msa=False,
        n_eff_full=0.0,
        query_len=l_q,
        partner_len=p_len,
        base_node_feat=base_node,
        coord_n_ca_c_o=all_coords,
        coord_mask=all_cmask,
        torsion_pair_contig=torsion_pair_contig,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        has_3d_edge=has_3d_edge,
        rev_edge_slot=rev_edge_slot,
        same_chain=same_chain,
        aa_u8=aa_u8,
        homolog_aa_u8=np.full((MAX_HOMOLOGS, l_q), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8),
        homolog_valid=np.zeros(MAX_HOMOLOGS, dtype=np.bool_),
        deep_aa_target=np.zeros((l_q, NUM_AA_CHANNELS), dtype=np.float32),
        deep_msa_valid=np.zeros(l_q, dtype=np.bool_),
        deep_t_jet=np.zeros(l_q, dtype=np.float32),
        indel_hmm_trans=np.zeros((l_q, NUM_INDEL_HMM_CHANNELS), dtype=np.float32),
        indel_hmm_valid=np.zeros(l_q, dtype=np.uint8),
        indel_ins_aa_u8=np.zeros((l_q, NUM_AA_CHANNELS), dtype=np.uint8),
        aux_site_flags=np.zeros(l_q, dtype=np.uint16),
        aux_cont=np.zeros((l_q, NUM_AUX_CONT_CHANNELS), dtype=np.float32),
        pvtopo_target=np.zeros((l_q, NUM_PVTOPO_STATES), dtype=np.float32),
        phylo_kingdom_rate=np.zeros((l_q, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32),
    )


def _build_synthetic_pvvep02_evo_sample(ref_cfg: dict[str, Any]) -> Any:
    """Builds a deterministic synthetic `EvoV2SampleRecord` exercising all 3 shells + clade jump/depth."""
    from .constants import AuxPresenceFlags, MAX_HOMOLOGS, UNKNOWN_OR_GAP_AA_U8
    from .dataset import ApcMiCsrView
    from .features import build_dual_graph_numpy
    from .model_v2 import EVO_V2_NODE_IN_DIM, EvoTowerV2Config, EvoV2SampleRecord

    cfg = EvoTowerV2Config.from_dict(ref_cfg)
    l_len = max(40, int(cfg.k_neighbors) + 6)
    rng = np.random.default_rng(888)
    node_feat = np.zeros((l_len, int(cfg.node_in_dim)), dtype=np.float32)

    active = np.ones(l_len, dtype=np.bool_)
    active[5] = False  # Exercise masked / absent MSA column
    active[17] = False
    for sh in range(NUM_PHYLO_SHELLS):
        raw_p = rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=l_len).astype(np.float32)
        sh_active = active.copy()
        if sh == 0:
            sh_active[10:14] = False  # Exercise partial shell availability
        node_feat[:, sh * 20 : (sh + 1) * 20] = raw_p * sh_active[:, None].astype(np.float32)
        node_feat[:, 60 + sh] = sh_active.astype(np.float32)
        node_feat[:, 63 + sh] = (0.35 + 0.25 * sh) * sh_active.astype(np.float32)
    node_feat[:, 66] = 0.85 * active.astype(np.float32)  # tier_log1p_neff
    node_feat[:, 67:71] = rng.uniform(0.05, 0.75, size=(l_len, 4)).astype(np.float32) * active[:, None]
    node_feat[:, 71] = active.astype(np.float32)  # has_msa_col
    node_feat[:, 72] = active.astype(np.float32)  # has_msa_prot
    # Non-zero evo_clade_jump [73:93] and evo_clade_depth [93:113]
    node_feat[:, 73:93] = rng.uniform(0.0, 1.0, size=(l_len, 20)).astype(np.float32) * active[:, None]
    node_feat[:, 93:113] = rng.uniform(0.0, 1.0, size=(l_len, 20)).astype(np.float32) * active[:, None]
    pos = np.arange(l_len, dtype=np.float32)
    dist_c = np.float32(l_len - 1) - pos
    node_feat[:, 113] = np.exp(-pos / 10.0)
    node_feat[:, 114] = np.exp(-pos / 40.0)
    node_feat[:, 115] = np.exp(-dist_c / 10.0)
    node_feat[:, 116] = np.exp(-dist_c / 40.0)
    node_feat[:, 117] = pos / np.float32(l_len - 1)
    node_feat[:, 118] = np.float32(math.log1p(l_len) / 8.0)
    if cfg.use_gemme_wtfree:
        raw_epi = rng.normal(0.0, 2.5, size=(l_len, NUM_AA_CHANNELS)).astype(np.float32)
        raw_epi -= raw_epi.mean(axis=-1, keepdims=True)
        raw_ind = rng.normal(0.0, 1.8, size=(l_len, NUM_AA_CHANNELS)).astype(np.float32)
        raw_ind -= raw_ind.mean(axis=-1, keepdims=True)
        node_feat[:, 119:139] = raw_epi * active[:, None].astype(np.float32)
        node_feat[:, 139:159] = raw_ind * active[:, None].astype(np.float32)

    # Synthetic symmetric APC-MI CSR
    row_offsets = [0]
    dsts: list[int] = []
    vals: list[float] = []
    for i in range(l_len):
        for offset in (8, 15, 22):
            for j in (i - offset, i + offset):
                if 0 <= j < l_len and j != i:
                    dsts.append(j)
                    vals.append(0.15 + 0.05 * ((i + j) % 5))
        row_offsets.append(len(dsts))
    apc_csr = ApcMiCsrView(
        row_offsets=np.asarray(row_offsets, dtype=np.uint32),
        edge_dst=np.asarray(dsts, dtype=np.uint16),
        edge_val_f16=np.asarray(vals, dtype=np.float16),
        base_offset=0,
    )

    gcfg = DualGraphConfig.for_k(k_neighbors=cfg.k_neighbors, max_rel_pos=cfg.max_rel_pos)
    nbr_idx, edge_mask, _, rev_edge_slot, apc_mi_val = build_dual_graph_numpy(
        seq_len=l_len,
        regime=ModalityRegime.MSA_ONLY,
        ca_coords=None,
        coord_mask=None,
        apc_csr=apc_csr,
        crop_start=0,
        graph_cfg=gcfg,
    )
    local_radius = max(gcfg.msa_local_k // 2, 1)
    row_i = np.arange(l_len, dtype=np.int32)[:, None]
    is_local_seq = (edge_mask & (np.abs(nbr_idx - row_i) <= local_radius)).astype(np.float32)

    aa_u8 = (np.arange(l_len, dtype=np.uint8) * 5 + 1) % NUM_AA_CHANNELS
    return EvoV2SampleRecord(
        accession="synthetic_pvvep02_evo",
        stratum=3,
        aux_flags=int(AuxPresenceFlags.HAS_MSA | AuxPresenceFlags.HAS_CLADE_JUMP),
        has_msa=True,
        n_eff_full=120.0,
        seq_len=l_len,
        node_feat=node_feat,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        rev_edge_slot=rev_edge_slot,
        apc_mi_val=apc_mi_val,
        is_local_seq=is_local_seq,
        aa_u8=aa_u8,
        homolog_aa_u8=np.full((MAX_HOMOLOGS, l_len), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8),
        homolog_valid=np.zeros(MAX_HOMOLOGS, dtype=np.bool_),
        deep_aa_target=np.zeros((l_len, NUM_AA_CHANNELS), dtype=np.float32),
        deep_msa_valid=np.zeros(l_len, dtype=np.bool_),
        deep_t_jet=np.zeros(l_len, dtype=np.float32),
        indel_hmm_trans=np.zeros((l_len, NUM_INDEL_HMM_CHANNELS), dtype=np.float32),
        indel_hmm_valid=np.zeros(l_len, dtype=np.uint8),
        indel_ins_aa_u8=np.zeros((l_len, NUM_AA_CHANNELS), dtype=np.uint8),
        aux_site_flags=np.zeros(l_len, dtype=np.uint16),
        msa_col_masked=~active,
        is_superres_tier=False,
    )


def _verify_pvvep02_pytorch_vs_numpy_parity(
    *,
    mmap_model: MmapPvvep02Model,
    s3d_ref_cfg: dict[str, Any] | None,
    s3d_state_dicts: list[dict[str, np.ndarray]],
    s3d_samples: list[Any],
    evo_ref_cfg: dict[str, Any] | None,
    evo_state_dicts: list[dict[str, np.ndarray]],
    evo_samples: list[Any],
    parity_tol: float,
) -> dict[str, Any]:
    import torch

    from .model import score_multi_mutant_delta_e, score_single_mutant_delta_e
    from .model_v2 import (
        EvoTowerV2,
        EvoTowerV2Config,
        Struct3dTowerV2,
        Struct3dTowerV2Config,
        collate_evo_v2_batch,
        collate_struct3d_v2_batch,
        compute_tower_rms_scale,
        extract_struct3d_c3d_weights_torch,
        quarantine_struct3d_query_edges,
    )

    hdr = mmap_model.header
    use_conf_rms = hdr.fusion_mode in (
        PVVEP02_FUSION_C3D_GATED_ADDITIVE,
        PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS,
    )
    report: dict[str, Any] = {"tolerance": parity_tol, "passed": True}
    overall_max = 0.0

    with torch.no_grad():
        if s3d_ref_cfg is not None and s3d_state_dicts and s3d_samples:
            cfg = Struct3dTowerV2Config.from_dict(s3d_ref_cfg)
            torch_models: list[Struct3dTowerV2] = []
            for sd in s3d_state_dicts:
                m = Struct3dTowerV2(cfg)
                missing, unexpected = m.load_state_dict(
                    {k: torch.from_numpy(v.copy()) for k, v in sd.items()},
                    strict=False,
                )
                non_aux_missing = [k for k in missing if not _is_aux_key(k)]
                if non_aux_missing or unexpected:
                    raise ValueError(
                        f"PVVEP02 Struct3d parity state_dict mismatch: missing={non_aux_missing}, unexpected={unexpected}"
                    )
                m.eval()
                torch_models.append(m)

            max_dh = max_dj = max_dind = max_dins = max_dde_s = max_dde_m = max_dsig = 0.0
            k_q = int(cfg.k_neighbors)
            for sample in s3d_samples:
                batch = collate_struct3d_v2_batch([sample])
                h_pt = j_pt = ind_pt = ins_pt = None
                for tm in torch_models:
                    out = tm(batch, return_aux=False)
                    if h_pt is None:
                        h_pt = out.h_i[0].to(torch.float64)
                        j_pt = out.J_ij[0].to(torch.float64)
                        ind_pt = out.indel_hmm_logits[0].to(torch.float64)
                        ins_pt = out.ins_aa_logits[0].to(torch.float64)
                    else:
                        h_pt += out.h_i[0].to(torch.float64)
                        j_pt += out.J_ij[0].to(torch.float64)
                        ind_pt += out.indel_hmm_logits[0].to(torch.float64)
                        ins_pt += out.ins_aa_logits[0].to(torch.float64)
                inv_m = 1.0 / float(len(torch_models))
                assert h_pt is not None and j_pt is not None and ind_pt is not None and ins_pt is not None
                h_pt_f = (h_pt * inv_m).to(torch.float32)
                j_pt_f = (j_pt * inv_m).to(torch.float32)
                ind_pt_f = (ind_pt * inv_m).to(torch.float32)
                ins_pt_f = (ins_pt * inv_m).to(torch.float32)

                h_np, j_np, ind_np, ins_np = numpy_infer_pvvep02_struct3d(mmap_model, sample)

                max_dh = max(max_dh, float(np.max(np.abs(h_pt_f.numpy() - h_np))))
                max_dj = max(max_dj, float(np.max(np.abs(j_pt_f.numpy() - j_np))))
                max_dind = max(max_dind, float(np.max(np.abs(ind_pt_f.numpy() - ind_np))))
                max_dins = max(max_dins, float(np.max(np.abs(ins_pt_f.numpy() - ins_np))))

                nbr_q_t, q_em_t, _ = quarantine_struct3d_query_edges(
                    nbr_idx=batch["nbr_idx"],
                    edge_mask=batch["edge_mask"],
                    rev_edge_slot=batch["rev_edge_slot"],
                    same_chain=batch["same_chain"],
                    query_lengths=batch["query_lengths"],
                    k_query=k_q,
                )
                nbr_q_np, q_em_np, _ = quarantine_struct3d_query_edges_numpy(
                    sample.nbr_idx, sample.edge_mask, sample.rev_edge_slot, sample.same_chain, sample.query_len, k_q
                )
                de_pt = score_single_mutant_delta_e(
                    h_pt_f.unsqueeze(0), j_pt_f.unsqueeze(0), nbr_q_t, q_em_t, batch["aa_u8"]
                )[0].numpy()
                de_np = numpy_single_mutant_delta_e(h_np, j_np, nbr_q_np, q_em_np, sample.aa_u8)
                max_dde_s = max(max_dde_s, float(np.max(np.abs(de_pt - de_np))))

                s3d_sw_pt = (
                    extract_struct3d_c3d_weights_torch(batch["base_node_feat"][0], sample.query_len)
                    if use_conf_rms
                    else None
                )
                s3d_sw_np = (
                    extract_struct3d_c3d_weights_numpy(sample.base_node_feat, sample.query_len)
                    if use_conf_rms
                    else None
                )
                sig_pt = float(
                    compute_tower_rms_scale(
                        h_pt_f, j_pt_f, nbr_q_t[0], q_em_t[0], batch["aa_u8"][0], batch["res_mask"][0],
                        eps=hdr.rms_eps, min_scale=hdr.rms_min_scale, site_weights=s3d_sw_pt,
                    ).item()
                )
                sig_np = numpy_tower_rms_scale(
                    h_np, j_np, nbr_q_np, q_em_np, sample.aa_u8,
                    eps=hdr.rms_eps, min_scale=hdr.rms_min_scale, site_weights=s3d_sw_np,
                )
                max_dsig = max(max_dsig, abs(sig_pt - sig_np))

                valid_pos = [i for i, a in enumerate(sample.aa_u8.tolist()) if 0 <= a < NUM_AA_CHANNELS]
                if len(valid_pos) >= 2:
                    p0, p1 = valid_pos[0], valid_pos[min(3, len(valid_pos) - 1)]
                    muts = [(p0, (int(sample.aa_u8[p0]) + 1) % 20), (p1, (int(sample.aa_u8[p1]) + 2) % 20)]
                    dm_pt = score_multi_mutant_delta_e(h_pt_f, j_pt_f, nbr_q_t[0], q_em_t[0], batch["aa_u8"][0], muts)
                    dm_np = numpy_multi_mutant_delta_e(h_np, j_np, nbr_q_np, q_em_np, sample.aa_u8, muts)
                    max_dde_m = max(max_dde_m, abs(dm_pt - dm_np))

            s3d_max = max(max_dh, max_dj, max_dind, max_dins, max_dde_s, max_dde_m, max_dsig)
            overall_max = max(overall_max, s3d_max)
            report["struct3d"] = {
                "num_cases": len(s3d_samples),
                "max_abs_diff_h_i": max_dh,
                "max_abs_diff_J_ij": max_dj,
                "max_abs_diff_indel_hmm": max_dind,
                "max_abs_diff_ins_aa": max_dins,
                "max_abs_diff_single_delta_e": max_dde_s,
                "max_abs_diff_multi_delta_e": max_dde_m,
                "max_abs_diff_rms_scale": max_dsig,
                "overall_max_abs_diff": s3d_max,
                "passed": s3d_max < parity_tol,
            }

        if evo_ref_cfg is not None and evo_state_dicts and evo_samples:
            cfg_e = EvoTowerV2Config.from_dict(evo_ref_cfg)
            torch_evo_models: list[EvoTowerV2] = []
            for sd in evo_state_dicts:
                m = EvoTowerV2(cfg_e)
                missing, unexpected = m.load_state_dict(
                    {k: torch.from_numpy(v.copy()) for k, v in sd.items()},
                    strict=False,
                )
                non_aux_missing = [k for k in missing if not k.startswith("aux_")]
                if non_aux_missing or unexpected:
                    raise ValueError(
                        f"PVVEP02 Evo parity state_dict mismatch: missing={non_aux_missing}, unexpected={unexpected}"
                    )
                m.eval()
                torch_evo_models.append(m)

            max_dh = max_dj = max_dind = max_dins = max_dde_s = max_dde_m = max_dsig = 0.0
            for sample in evo_samples:
                batch = collate_evo_v2_batch([sample])
                h_pt = j_pt = ind_pt = ins_pt = None
                for tm in torch_evo_models:
                    out = tm(batch, return_aux=False)
                    if h_pt is None:
                        h_pt = out.h_i[0].to(torch.float64)
                        j_pt = out.J_ij[0].to(torch.float64)
                        ind_pt = out.indel_hmm_logits[0].to(torch.float64)
                        ins_pt = out.ins_aa_logits[0].to(torch.float64)
                    else:
                        h_pt += out.h_i[0].to(torch.float64)
                        j_pt += out.J_ij[0].to(torch.float64)
                        ind_pt += out.indel_hmm_logits[0].to(torch.float64)
                        ins_pt += out.ins_aa_logits[0].to(torch.float64)
                inv_m = 1.0 / float(len(torch_evo_models))
                assert h_pt is not None and j_pt is not None and ind_pt is not None and ins_pt is not None
                h_pt_f = (h_pt * inv_m).to(torch.float32)
                j_pt_f = (j_pt * inv_m).to(torch.float32)
                ind_pt_f = (ind_pt * inv_m).to(torch.float32)
                ins_pt_f = (ins_pt * inv_m).to(torch.float32)

                h_np, j_np, ind_np, ins_np = numpy_infer_pvvep02_evo(mmap_model, sample)

                max_dh = max(max_dh, float(np.max(np.abs(h_pt_f.numpy() - h_np))))
                max_dj = max(max_dj, float(np.max(np.abs(j_pt_f.numpy() - j_np))))
                max_dind = max(max_dind, float(np.max(np.abs(ind_pt_f.numpy() - ind_np))))
                max_dins = max(max_dins, float(np.max(np.abs(ins_pt_f.numpy() - ins_np))))

                de_pt = score_single_mutant_delta_e(
                    h_pt_f.unsqueeze(0), j_pt_f.unsqueeze(0), batch["nbr_idx"], batch["edge_mask"], batch["aa_u8"]
                )[0].numpy()
                de_np = numpy_single_mutant_delta_e(h_np, j_np, sample.nbr_idx, sample.edge_mask, sample.aa_u8)
                max_dde_s = max(max_dde_s, float(np.max(np.abs(de_pt - de_np))))

                evo_sw_pt = (batch["node_feat"][0, :, 71] > 0.5).to(torch.float32) if use_conf_rms else None
                evo_sw_np = (
                    (np.asarray(sample.node_feat, dtype=np.float32)[:, 71] > 0.5).astype(np.float32)
                    if use_conf_rms
                    else None
                )
                sig_pt = float(
                    compute_tower_rms_scale(
                        h_pt_f, j_pt_f, batch["nbr_idx"][0], batch["edge_mask"][0], batch["aa_u8"][0], batch["res_mask"][0],
                        eps=hdr.rms_eps, min_scale=hdr.rms_min_scale, site_weights=evo_sw_pt,
                    ).item()
                )
                sig_np = numpy_tower_rms_scale(
                    h_np, j_np, sample.nbr_idx, sample.edge_mask, sample.aa_u8,
                    eps=hdr.rms_eps, min_scale=hdr.rms_min_scale, site_weights=evo_sw_np,
                )
                max_dsig = max(max_dsig, abs(sig_pt - sig_np))

                valid_pos = [i for i, a in enumerate(sample.aa_u8.tolist()) if 0 <= a < NUM_AA_CHANNELS]
                if len(valid_pos) >= 2:
                    p0, p1 = valid_pos[0], valid_pos[min(3, len(valid_pos) - 1)]
                    muts = [(p0, (int(sample.aa_u8[p0]) + 1) % 20), (p1, (int(sample.aa_u8[p1]) + 2) % 20)]
                    dm_pt = score_multi_mutant_delta_e(
                        h_pt_f, j_pt_f, batch["nbr_idx"][0], batch["edge_mask"][0], batch["aa_u8"][0], muts
                    )
                    dm_np = numpy_multi_mutant_delta_e(h_np, j_np, sample.nbr_idx, sample.edge_mask, sample.aa_u8, muts)
                    max_dde_m = max(max_dde_m, abs(dm_pt - dm_np))

                if hdr.fusion_gemme_alpha > 0.0:
                    g_rng = np.random.default_rng(3100 + int(sample.seq_len))
                    synth_g = g_rng.normal(-1.2, 0.9, size=(sample.seq_len, NUM_AA_CHANNELS)).astype(np.float32)
                    de_b_pt, sig_eff_pt, sig_g_pt, a_eff_pt = numpy_blend_evo_with_prod_gemme(
                        de_pt, sig_pt, synth_g, sample.aa_u8,
                        fusion_gemme_alpha=hdr.fusion_gemme_alpha,
                        eps=hdr.rms_eps, min_scale=hdr.rms_min_scale, site_weights=evo_sw_np,
                    )
                    de_b_np, sig_eff_np, sig_g_np, a_eff_np = numpy_blend_evo_with_prod_gemme(
                        de_np, sig_np, synth_g, sample.aa_u8,
                        fusion_gemme_alpha=hdr.fusion_gemme_alpha,
                        eps=hdr.rms_eps, min_scale=hdr.rms_min_scale, site_weights=evo_sw_np,
                    )
                    assert sig_g_pt is not None and sig_g_np is not None
                    max_dsig = max(max_dsig, abs(sig_g_pt - sig_g_np), abs(sig_eff_pt - sig_eff_np))
                    z_pt = de_b_pt / np.float32(max(sig_eff_pt, hdr.rms_min_scale))
                    z_np = de_b_np / np.float32(max(sig_eff_np, hdr.rms_min_scale))
                    max_dde_s = max(max_dde_s, float(np.max(np.abs(z_pt - z_np))))
                    if len(valid_pos) >= 2:
                        ones_w = np.ones(sample.seq_len, dtype=np.float32)
                        zeros_w = np.zeros(sample.seq_len, dtype=np.float32)
                        bm_pt = numpy_fuse_pvvep02_multi_mutant(
                            single_delta_e=z_pt, wt_aa=sample.aa_u8, mutations=muts,
                            alpha_3d=zeros_w, beta_evo=ones_w,
                            evo_potts=(j_pt_f.numpy(), sample.nbr_idx, sample.edge_mask, sig_pt),
                            alpha_eff=a_eff_pt, sigma_evo_eff=sig_eff_pt, rms_min_scale=hdr.rms_min_scale,
                        )
                        bm_np = numpy_fuse_pvvep02_multi_mutant(
                            single_delta_e=z_np, wt_aa=sample.aa_u8, mutations=muts,
                            alpha_3d=zeros_w, beta_evo=ones_w,
                            evo_potts=(j_np, sample.nbr_idx, sample.edge_mask, sig_np),
                            alpha_eff=a_eff_np, sigma_evo_eff=sig_eff_np, rms_min_scale=hdr.rms_min_scale,
                        )
                        max_dde_m = max(max_dde_m, abs(bm_pt - bm_np))

            evo_max = max(max_dh, max_dj, max_dind, max_dins, max_dde_s, max_dde_m, max_dsig)
            overall_max = max(overall_max, evo_max)
            report["evo"] = {
                "num_cases": len(evo_samples),
                "max_abs_diff_h_i": max_dh,
                "max_abs_diff_J_ij": max_dj,
                "max_abs_diff_indel_hmm": max_dind,
                "max_abs_diff_ins_aa": max_dins,
                "max_abs_diff_single_delta_e": max_dde_s,
                "max_abs_diff_multi_delta_e": max_dde_m,
                "max_abs_diff_rms_scale": max_dsig,
                "overall_max_abs_diff": evo_max,
                "passed": evo_max < parity_tol,
            }

    report["overall_max_abs_diff"] = overall_max
    if overall_max >= parity_tol:
        raise AssertionError(
            f"PVVEP02 PyTorch-vs-NumPy parity failed: max |Delta| = {overall_max:.3e} >= {parity_tol:.3e} "
            f"(report={json.dumps(report)})"
        )
    return report


def export_pvvep02_binary(
    *,
    struct3d_checkpoints: list[str | Path] | None = None,
    evo_checkpoints: list[str | Path] | None = None,
    out_path: str | Path,
    fusion_mode: str | int = "per_residue_convex",
    fusion_weight: float = PVVEP02_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = PVVEP02_DEFAULT_NEFF_RAMP_K,
    rms_eps: float = PVVEP02_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP02_DEFAULT_RMS_MIN_SCALE,
    fusion_cons_lambda: float | None = None,
    fusion_gemme_alpha: float = PVVEP02_DEFAULT_FUSION_GEMME_ALPHA,
    use_raw_weights: bool = False,
    verify_struct3d_samples: list[Any] | None = None,
    verify_evo_samples: list[Any] | None = None,
    auto_synthetic_verify: bool = True,
    out_meta_json: str | Path | None = None,
    parity_tol: float = 1.0e-4,
    model_license: str = "CC-BY-NC-4.0",
) -> dict[str, Any]:
    """Atomically exports independent `Struct3dTowerV2` and/or `EvoTowerV2/V3` ensembles to `PVVEP02`."""
    s3d_paths = list(struct3d_checkpoints) if struct3d_checkpoints else []
    evo_paths = list(evo_checkpoints) if evo_checkpoints else []
    if not s3d_paths and not evo_paths:
        raise ValueError("PVVEP02 export requires at least one --struct3d-checkpoints or --evo-checkpoints path")
    if len(s3d_paths) > PVVEP02_MAX_MEMBERS:
        raise ValueError(f"PVVEP02 supports at most {PVVEP02_MAX_MEMBERS} Struct3d members, got {len(s3d_paths)}")
    if len(evo_paths) > PVVEP02_MAX_MEMBERS:
        raise ValueError(f"PVVEP02 supports at most {PVVEP02_MAX_MEMBERS} Evo members, got {len(evo_paths)}")

    fusion_mode_code = _parse_pvvep02_fusion_mode(fusion_mode)
    if fusion_mode_code == PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS:
        resolved_cons_lambda = (
            float(PVVEP02_DEFAULT_FUSION_CONS_LAMBDA)
            if fusion_cons_lambda is None
            else float(fusion_cons_lambda)
        )
    else:
        if fusion_cons_lambda is not None and float(fusion_cons_lambda) != 0.0:
            raise ValueError(
                f"fusion_cons_lambda must be 0.0 (or omitted) when fusion_mode != 'c3d_gated_additive_cons', "
                f"got {fusion_cons_lambda!r}"
            )
        resolved_cons_lambda = 0.0

    resolved_gemme_alpha = float(fusion_gemme_alpha)
    if not math.isfinite(resolved_gemme_alpha) or resolved_gemme_alpha < 0.0 or resolved_gemme_alpha > 1.0:
        raise ValueError(f"fusion_gemme_alpha must be finite in [0.0, 1.0], got {fusion_gemme_alpha!r}")
    if resolved_gemme_alpha > 0.0 and not evo_paths:
        raise ValueError("fusion_gemme_alpha > 0.0 requires at least one --evo-checkpoints path")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".tmp_{out_p.name}.{os.getpid()}")

    flags = 0
    payload = bytearray()

    # ---- Load & pack Struct3dTowerV2 members ----
    s3d_cfgs: list[dict[str, Any]] = []
    s3d_sds: list[dict[str, np.ndarray]] = []
    s3d_ref_cfg: dict[str, Any] | None = None
    s3d_payload_offset = 0
    s3d_member_stride = 0
    s3d_hidden = s3d_msg = s3d_ffn = s3d_jh = s3d_gb = s3d_layers = 0
    s3d_k = s3d_pk = s3d_max_p = s3d_node_in = s3d_edge_in = s3d_rbf = s3d_rel = 0
    s3d_ln_eps = s3d_rbf_min = s3d_rbf_max = s3d_p_cut = 0.0

    if s3d_paths:
        flags |= PVVEP02_FLAG_HAS_STRUCT3D
        for cp in s3d_paths:
            cfg, sd = load_checkpoint_weights_for_export(
                cp, use_raw_weights=use_raw_weights, expected_arch="pvvep02_struct3d"
            )
            s3d_cfgs.append(cfg)
            s3d_sds.append(sd)
        s3d_ref_cfg = s3d_cfgs[0]
        for idx, c in enumerate(s3d_cfgs[1:], start=1):
            for key in (
                "hidden_dim",
                "msg_dim",
                "ffn_dim",
                "j_head_hidden",
                "global_ctx_bottleneck",
                "num_layers",
                "k_neighbors",
                "partner_k_neighbors",
                "max_partner_nodes",
                "partner_cutoff_angstrom",
                "num_rbf",
                "max_rel_pos",
                "ln_eps",
            ):
                if c.get(key) != s3d_ref_cfg.get(key):
                    raise ValueError(
                        f"PVVEP02 Struct3d member {idx} config mismatch on {key}: {c.get(key)} != {s3d_ref_cfg.get(key)}"
                    )
        s3d_hidden = int(s3d_ref_cfg["hidden_dim"])
        s3d_msg = int(s3d_ref_cfg["msg_dim"])
        s3d_ffn = int(s3d_ref_cfg["ffn_dim"])
        s3d_jh = int(s3d_ref_cfg["j_head_hidden"])
        s3d_gb = int(s3d_ref_cfg["global_ctx_bottleneck"])
        s3d_layers = int(s3d_ref_cfg["num_layers"])
        s3d_k = int(s3d_ref_cfg["k_neighbors"])
        s3d_pk = int(s3d_ref_cfg.get("partner_k_neighbors", PVVEP02_DEFAULT_PARTNER_K_NEIGHBORS))
        s3d_max_p = int(s3d_ref_cfg.get("max_partner_nodes", MAX_PARTNER_RESIDUES))
        s3d_rbf = int(s3d_ref_cfg["num_rbf"])
        s3d_rel = int(s3d_ref_cfg["max_rel_pos"])
        s3d_node_in = PVVEP02_STRUCT3D_NODE_IN_DIM
        s3d_edge_in = compute_pvvep02_struct3d_edge_in_dim(s3d_rbf, s3d_rel)
        s3d_ln_eps = float(s3d_ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS))
        s3d_rbf_min = float(VEP_RBF_D_MIN)
        s3d_rbf_max = float(VEP_RBF_D_MAX)
        s3d_p_cut = float(s3d_ref_cfg.get("partner_cutoff_angstrom", PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM))

        s3d_specs = _tensor_specs_for_pvvep02_struct3d(
            hidden_dim=s3d_hidden,
            msg_dim=s3d_msg,
            ffn_dim=s3d_ffn,
            j_head_hidden=s3d_jh,
            global_ctx_bottleneck=s3d_gb,
            num_layers=s3d_layers,
            node_in_dim=s3d_node_in,
            edge_in_dim=s3d_edge_in,
        )
        s3d_member_stride = _specs_stride_bytes(s3d_specs)
        s3d_payload_offset = PVVEP02_HEADER_BYTES
        for m_idx, sd in enumerate(s3d_sds):
            _pack_member_into_payload(payload, sd, s3d_specs, s3d_member_stride, f"PVVEP02 Struct3d member {m_idx}")

    # ---- Load & pack EvoTowerV2 members ----
    evo_cfgs: list[dict[str, Any]] = []
    evo_sds: list[dict[str, np.ndarray]] = []
    evo_ref_cfg: dict[str, Any] | None = None
    evo_payload_offset = 0
    evo_member_stride = 0
    evo_hidden = evo_msg = evo_ffn = evo_jh = evo_gb = evo_layers = 0
    evo_k = evo_node_in = evo_edge_in = evo_rel = evo_pssm_h = evo_clade_h = 0
    evo_ln_eps = evo_pssm_eps = evo_pssm_max = evo_clade_max = 0.0
    evo_pssm_blosum_k = 0.0
    evo_js_shrink_k = 0.0
    evo_ctmc_k = 0.0
    evo_gemme_h = 0
    evo_gemme_max = 0.0
    evo_j_low_rank = 0

    if evo_paths:
        flags |= PVVEP02_FLAG_HAS_EVO
        for cp in evo_paths:
            cfg, sd = load_checkpoint_weights_for_export(
                cp, use_raw_weights=use_raw_weights, expected_arch="pvvep02_evo"
            )
            evo_cfgs.append(cfg)
            evo_sds.append(sd)
        evo_ref_cfg = evo_cfgs[0]
        evo_defaults: dict[str, Any] = {
            "use_pssm_skip": False,
            "pssm_skip_eps": PVVEP02_DEFAULT_PSSM_SKIP_EPS,
            "pssm_skip_max_scale": PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE,
            "pssm_skip_hidden": PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
            "use_pssm_blosum": False,
            "pssm_blosum_k": PVVEP02_DEFAULT_PSSM_BLOSUM_K,
            "use_pssm_ctmc": False,
            "ctmc_k": PVVEP02_DEFAULT_EVO_CTMC_K,
            "use_js_shrink": False,
            "js_shrink_k": PVVEP02_DEFAULT_JS_SHRINK_K,
            "use_clade_skip": False,
            "clade_skip_max_scale": PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE,
            "clade_skip_hidden": PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN,
            "use_gemme_wtfree": False,
            "gemme_skip_hidden": PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
            "gemme_skip_max_scale": PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
            "j_low_rank": 0,
        }
        for idx, c in enumerate(evo_cfgs[1:], start=1):
            for key in (
                "hidden_dim",
                "msg_dim",
                "ffn_dim",
                "j_head_hidden",
                "global_ctx_bottleneck",
                "num_layers",
                "k_neighbors",
                "max_rel_pos",
                "ln_eps",
                "use_pssm_skip",
                "pssm_skip_eps",
                "pssm_skip_max_scale",
                "pssm_skip_hidden",
                "use_pssm_blosum",
                "pssm_blosum_k",
                "use_pssm_ctmc",
                "ctmc_k",
                "use_js_shrink",
                "js_shrink_k",
                "use_clade_skip",
                "clade_skip_max_scale",
                "clade_skip_hidden",
                "use_gemme_wtfree",
                "gemme_skip_hidden",
                "gemme_skip_max_scale",
                "j_low_rank",
            ):
                dflt = evo_defaults.get(key)
                if c.get(key, dflt) != evo_ref_cfg.get(key, dflt):
                    raise ValueError(
                        f"PVVEP02 Evo member {idx} config mismatch on {key}: "
                        f"{c.get(key, dflt)} != {evo_ref_cfg.get(key, dflt)}"
                    )
        evo_use_pssm = bool(evo_ref_cfg.get("use_pssm_skip", False))
        evo_use_pssm_blosum = bool(evo_ref_cfg.get("use_pssm_blosum", False))
        evo_use_ctmc = bool(evo_ref_cfg.get("use_pssm_ctmc", False))
        evo_use_js_shrink = bool(evo_ref_cfg.get("use_js_shrink", False))
        evo_use_clade = bool(evo_ref_cfg.get("use_clade_skip", False))
        evo_use_gemme = bool(evo_ref_cfg.get("use_gemme_wtfree", False))
        evo_j_low_rank = int(evo_ref_cfg.get("j_low_rank", 0))
        if evo_use_pssm_blosum and not evo_use_pssm:
            raise ValueError("PVVEP02 Evo checkpoint has use_pssm_blosum=True without use_pssm_skip=True")
        if evo_use_ctmc and not evo_use_pssm:
            raise ValueError("PVVEP02 Evo checkpoint has use_pssm_ctmc=True without use_pssm_skip=True")
        if evo_use_ctmc and evo_use_pssm_blosum:
            raise ValueError("PVVEP02 Evo checkpoint has both use_pssm_ctmc=True and use_pssm_blosum=True")
        if evo_use_pssm:
            flags |= PVVEP02_FLAG_EVO_USE_PSSM_SKIP
        if evo_use_clade:
            flags |= PVVEP02_FLAG_EVO_USE_CLADE_SKIP
        if evo_use_pssm_blosum:
            flags |= PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM
            evo_pssm_blosum_k = float(evo_ref_cfg.get("pssm_blosum_k", PVVEP02_DEFAULT_PSSM_BLOSUM_K))
        if evo_use_js_shrink:
            flags |= PVVEP02_FLAG_EVO_USE_JS_SHRINK
            evo_js_shrink_k = float(evo_ref_cfg.get("js_shrink_k", PVVEP02_DEFAULT_JS_SHRINK_K))
        if evo_use_gemme:
            flags |= PVVEP02_FLAG_EVO_USE_GEMME_WTFREE
            evo_gemme_h = int(evo_ref_cfg.get("gemme_skip_hidden", PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN))
            evo_gemme_max = float(evo_ref_cfg.get("gemme_skip_max_scale", PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE))
        if evo_use_ctmc:
            flags |= PVVEP02_FLAG_EVO_USE_CTMC_PRIOR
            evo_ctmc_k = float(evo_ref_cfg.get("ctmc_k", PVVEP02_DEFAULT_EVO_CTMC_K))
        if evo_j_low_rank > 0:
            flags |= PVVEP02_FLAG_EVO_USE_LOW_RANK_J

        evo_hidden = int(evo_ref_cfg["hidden_dim"])
        evo_msg = int(evo_ref_cfg["msg_dim"])
        evo_ffn = int(evo_ref_cfg["ffn_dim"])
        evo_jh = int(evo_ref_cfg["j_head_hidden"])
        evo_gb = int(evo_ref_cfg["global_ctx_bottleneck"])
        evo_layers = int(evo_ref_cfg["num_layers"])
        evo_k = int(evo_ref_cfg["k_neighbors"])
        evo_rel = int(evo_ref_cfg["max_rel_pos"])
        evo_node_in = PVVEP02_EVO_NODE_IN_DIM_V3 if evo_use_gemme else PVVEP02_EVO_NODE_IN_DIM
        evo_edge_in = compute_pvvep02_evo_edge_in_dim(evo_rel)
        evo_pssm_h = int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN))
        evo_clade_h = int(evo_ref_cfg.get("clade_skip_hidden", PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN))
        evo_ln_eps = float(evo_ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS))
        evo_pssm_eps = float(evo_ref_cfg.get("pssm_skip_eps", PVVEP02_DEFAULT_PSSM_SKIP_EPS))
        evo_pssm_max = float(evo_ref_cfg.get("pssm_skip_max_scale", PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE))
        evo_clade_max = float(evo_ref_cfg.get("clade_skip_max_scale", PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE))

        evo_specs = _tensor_specs_for_pvvep02_evo(
            hidden_dim=evo_hidden,
            msg_dim=evo_msg,
            ffn_dim=evo_ffn,
            j_head_hidden=evo_jh,
            global_ctx_bottleneck=evo_gb,
            num_layers=evo_layers,
            node_in_dim=evo_node_in,
            edge_in_dim=evo_edge_in,
            use_pssm_skip=evo_use_pssm,
            pssm_skip_hidden=evo_pssm_h,
            use_pssm_blosum=evo_use_pssm_blosum,
            use_ctmc_prior=evo_use_ctmc,
            use_clade_skip=evo_use_clade,
            clade_skip_hidden=evo_clade_h,
            use_gemme_wtfree=evo_use_gemme,
            gemme_skip_hidden=evo_gemme_h,
            j_low_rank=evo_j_low_rank,
        )
        evo_member_stride = _specs_stride_bytes(evo_specs)
        evo_payload_offset = PVVEP02_HEADER_BYTES + len(payload)
        for m_idx, sd in enumerate(evo_sds):
            export_sd = _prepare_evo_export_state_dict(
                sd, use_ctmc_prior=evo_use_ctmc, j_low_rank=evo_j_low_rank
            )
            _pack_member_into_payload(payload, export_sd, evo_specs, evo_member_stride, f"PVVEP02 Evo member {m_idx}")

    payload_bytes = bytes(payload)
    payload_crc = crc32c(payload_bytes)
    payload_sha = hashlib.sha256(payload_bytes).digest()

    header = Pvvep02Header(
        version=PVVEP02_VERSION,
        flags=flags,
        payload_offset=PVVEP02_HEADER_BYTES,
        payload_bytes=len(payload_bytes),
        s3d_payload_offset=s3d_payload_offset,
        s3d_member_stride_bytes=s3d_member_stride,
        evo_payload_offset=evo_payload_offset,
        evo_member_stride_bytes=evo_member_stride,
        payload_crc32c=payload_crc,
        header_crc32c=0,
        payload_sha256=payload_sha,
        num_members_3d=len(s3d_sds),
        s3d_hidden_dim=s3d_hidden,
        s3d_msg_dim=s3d_msg,
        s3d_ffn_dim=s3d_ffn,
        s3d_j_head_hidden=s3d_jh,
        s3d_global_ctx_bottleneck=s3d_gb,
        s3d_num_layers=s3d_layers,
        s3d_k_neighbors=s3d_k,
        s3d_partner_k_neighbors=s3d_pk,
        s3d_max_partner_nodes=s3d_max_p,
        s3d_node_in_dim=s3d_node_in,
        s3d_edge_in_dim=s3d_edge_in,
        s3d_num_rbf=s3d_rbf,
        s3d_max_rel_pos=s3d_rel,
        s3d_aux_heads_exported=0,
        s3d_reserved_u32=0,
        s3d_ln_eps=s3d_ln_eps,
        s3d_rbf_d_min=s3d_rbf_min,
        s3d_rbf_d_max=s3d_rbf_max,
        s3d_partner_cutoff_angstrom=s3d_p_cut,
        num_members_evo=len(evo_sds),
        evo_hidden_dim=evo_hidden,
        evo_msg_dim=evo_msg,
        evo_ffn_dim=evo_ffn,
        evo_j_head_hidden=evo_jh,
        evo_global_ctx_bottleneck=evo_gb,
        evo_num_layers=evo_layers,
        evo_k_neighbors=evo_k,
        evo_node_in_dim=evo_node_in,
        evo_edge_in_dim=evo_edge_in,
        evo_max_rel_pos=evo_rel,
        evo_pssm_skip_hidden=evo_pssm_h,
        evo_clade_skip_hidden=evo_clade_h,
        evo_ln_eps=evo_ln_eps,
        evo_pssm_skip_eps=evo_pssm_eps,
        evo_pssm_skip_max_scale=evo_pssm_max,
        evo_clade_skip_max_scale=evo_clade_max,
        fusion_mode=fusion_mode_code,
        ensemble_combine_mode=PVVEP02_ENSEMBLE_MEAN_POTTS,
        weight_dtype=PVVEP02_WEIGHT_DTYPE_FP32_BLIS,
        fusion_weight=float(fusion_weight),
        neff_ramp_k=float(neff_ramp_k),
        rms_eps=float(rms_eps),
        rms_min_scale=float(rms_min_scale),
        evo_pssm_blosum_k=float(evo_pssm_blosum_k),
        evo_js_shrink_k=float(evo_js_shrink_k),
        evo_ctmc_k=float(evo_ctmc_k),
        evo_gemme_skip_hidden=int(evo_gemme_h),
        evo_gemme_skip_max_scale=float(evo_gemme_max),
        evo_j_low_rank=int(evo_j_low_rank),
        fusion_cons_lambda=float(resolved_cons_lambda),
        fusion_gemme_alpha=float(resolved_gemme_alpha),
    )
    packed_hdr = header.pack()

    s3d_verify = list(verify_struct3d_samples) if verify_struct3d_samples else []
    evo_verify = list(verify_evo_samples) if verify_evo_samples else []
    if auto_synthetic_verify:
        if s3d_ref_cfg is not None and not s3d_verify:
            s3d_verify = [_build_synthetic_pvvep02_struct3d_sample(s3d_ref_cfg)]
        if evo_ref_cfg is not None and not evo_verify:
            evo_verify = [_build_synthetic_pvvep02_evo_sample(evo_ref_cfg)]

    parity_report: dict[str, Any] = {}
    try:
        with open(tmp_p, "wb") as fh:
            fh.write(packed_hdr)
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())

        # Fail-closed read-back verification + PyTorch<->NumPy parity check BEFORE atomic cutover!
        with MmapPvvep02Model(tmp_p) as mmap_model:
            if s3d_verify or evo_verify:
                parity_report = _verify_pvvep02_pytorch_vs_numpy_parity(
                    mmap_model=mmap_model,
                    s3d_ref_cfg=s3d_ref_cfg,
                    s3d_state_dicts=s3d_sds,
                    s3d_samples=s3d_verify,
                    evo_ref_cfg=evo_ref_cfg,
                    evo_state_dicts=evo_sds,
                    evo_samples=evo_verify,
                    parity_tol=parity_tol,
                )
        os.replace(tmp_p, out_p)
        _fsync_parent_dir(out_p)
    except BaseException:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        raise

    full_sha256 = _sha256_file_stream(out_p)
    with MmapPvvep02Model(out_p) as final_m:
        meta = final_m.header.to_metadata_dict()
    meta["file_bytes"] = out_p.stat().st_size
    meta["file_sha256_hex"] = full_sha256
    meta["weights_source"] = "raw" if use_raw_weights else "ema_if_present"
    meta["struct3d_checkpoints"] = [str(p) for p in s3d_paths]
    meta["evo_checkpoints"] = [str(p) for p in evo_paths]
    meta["model_license"] = model_license
    meta["license_document"] = "LICENSE-MODEL.md"
    meta["commercial_license_contact"] = "support@rexceltech.com"
    meta["parity"] = parity_report

    if out_meta_json is not None:
        _write_json_atomic(out_meta_json, meta)

    return meta


# ===========================================================================
# Clean-Break PVVEP05 (`v5`) Binary Format, Pure-NumPy Reference, 3-Pillar Fusion & S2 Indels
# ===========================================================================

# Exact 512-byte #[repr(C, align(64))] naturally aligned PVVEP05 header (0 implicit padding):
#   [0..8)     magic: [u8; 8] = b"PVVEP05\x00"
#   [8..12)    version: u32 = 5
#   [12..16)   flags: u32 (bit0=HAS_STRUCT3D, bit1=HAS_EVO, bit2=EVO_USE_GAUSS_DCA_SKIP)
#   [16..24)   payload_offset: u64 = 512
#   [24..32)   payload_bytes: u64
#   [32..40)   s3d_payload_offset: u64 (64B-aligned file-relative; 0 if num_members_3d == 0)
#   [40..48)   s3d_member_stride_bytes: u64 (64B-aligned; 0 if num_members_3d == 0)
#   [48..56)   evo_payload_offset: u64 (64B-aligned file-relative; 0 if num_members_evo == 0)
#   [56..64)   evo_member_stride_bytes: u64 (64B-aligned; 0 if num_members_evo == 0)
#   [64..68)   payload_crc32c: u32 (CRC-32C over [512..512+payload_bytes))
#   [68..72)   header_crc32c: u32 (CRC-32C over [0..68) || [72..512))
#   [72..104)  payload_sha256: [u8; 32]
#   [104..168) 16*u32 Struct3dTowerV3 dims (s3d_node_in_dim=80, s3d_edge_in_dim=483, s3d_aux_exported=0)
#   [168..184) 4*f32 Struct3dTowerV3 floats (rbf_d_min, rbf_d_max, partner_cutoff, ln_eps)
#   [184..256) 18*u32 EvoTowerV4 dims (num_members_evo, hidden, msg, ffn, jh, gb, layers, k,
#              node_in=238, edge_in=71, max_rel=32, j_low_rank=8, hopfield_rank=8,
#              pssm_h=16, clade_h=16, boltz_h=16, gdca_h, evo_aux_exported=0)
#   [256..292) 9*f32 EvoTowerV4 floats (ln_eps, pssm_eps, pssm_max, clade_max, boltz_max,
#              gdca_max, ctmc_k=16.0, js_shrink_k=64.0, evo_reserved_f32=0.0)
#   [292..304) 3*u32 Fusion/Indel ints (ensemble_combine_mode=0, weight_dtype=0, indel_reg_half_win=3)
#   [304..332) 7*f32 Fusion/Indel floats (fusion_weight, neff_ramp_k, rms_eps, rms_min_scale,
#              fusion_cons_lambda, boltz_wt_gamma0, indel_reg_beta)
#   [332..360) 6*f32 + 1*u32 Hierarchical 3-Pillar Fusion & Gating block (28 B):
#              [332..336) fusion_gemme_alpha_max: f32 (in [0, 1])
#              [336..340) fusion_gemme_neff_mid: f32 (> 0, default 16.0)
#              [340..344) fusion_gemme_gap_power: f32 (>= 0, default 0.0)
#              [344..348) fusion_phys_ddg_alpha: f32 (in [0, 1], default 0.0)
#              [348..352) fusion_msa_ic_floor: f32 (in [0, 1], default 1.0)
#              [352..356) fusion_afdb_pack_k: f32 (>= 0, default 0.0)
#              [356..360) default_indel_mode: u32 (0=PurePotts, 1=HybridS2, 2=UnifiedMdi, >=3 fail-closed)
#   [360..512) reserved: [u8; 152] (all zeros, fail-closed)
_PVVEP05_HEADER_STRUCT = struct.Struct("<8sIIQQQQQQII32s16I4f18I9f3I7f6fI152s")
assert _PVVEP05_HEADER_STRUCT.size == PVVEP05_HEADER_BYTES
_ZERO_RESERVED_152 = b"\x00" * PVVEP05_HEADER_RESERVED_BYTES


def _parse_pvvep05_indel_mode(mode: int | str) -> int:
    if isinstance(mode, bool):
        raise ValueError(f"default_indel_mode must be int or str, got bool {mode!r}")
    if isinstance(mode, int):
        if mode in (
            PVVEP05_INDEL_MODE_PURE_POTTS,
            PVVEP05_INDEL_MODE_HYBRID_S2,
            PVVEP05_INDEL_MODE_UNIFIED_MDI,
        ):
            return int(mode)
        raise ValueError(f"Unsupported PVVEP05 default_indel_mode={mode} (expected 0, 1, or 2)")
    norm = str(mode).strip().lower().replace("_", "-")
    if norm in ("pure-potts", "purepotts", "s2", "0"):
        return PVVEP05_INDEL_MODE_PURE_POTTS
    if norm in ("hybrid", "hybrid-s2", "hybrids2", "1"):
        return PVVEP05_INDEL_MODE_HYBRID_S2
    if norm in ("unified-mdi", "unifiedmdi", "unified", "2"):
        return PVVEP05_DEFAULT_INDEL_MODE_UNIFIED_MDI
    raise ValueError(
        f"Unsupported PVVEP05 default_indel_mode={mode!r} "
        "(expected 'pure_potts', 'hybrid_s2', 'unified_mdi', or '0'/'1'/'2')"
    )


def compute_member_layout(specs: tuple[TensorSpec, ...]) -> tuple[list[int], int]:
    """Returns `(relative_byte_offsets, total_64b_aligned_member_stride)` for `specs`."""
    offsets: list[int] = []
    cur = 0
    for spec in specs:
        offsets.append(cur)
        cur += align64(spec.numel * 4)
    return offsets, cur


def _tensor_specs_for_pvvep05_evo(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    node_in_dim: int = PVVEP05_EVO_NODE_IN_DIM,
    edge_in_dim: int = compute_pvvep05_evo_edge_in_dim(),
    j_low_rank: int = PVVEP05_DEFAULT_J_LOW_RANK,
    hopfield_rank: int = PVVEP05_DEFAULT_HOPFIELD_RANK,
    pssm_skip_hidden: int = PVVEP05_DEFAULT_PSSM_SKIP_HIDDEN,
    clade_skip_hidden: int = PVVEP05_DEFAULT_CLADE_SKIP_HIDDEN,
    boltz_skip_hidden: int = PVVEP05_DEFAULT_BOLTZ_SKIP_HIDDEN,
    use_gauss_dca_skip: bool = False,
    gauss_dca_skip_hidden: int = PVVEP05_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
) -> tuple[TensorSpec, ...]:
    """Canonical ordered tensor specs for one inference-only `EvoTowerV4` member inside `PVVEP05` (0 aux heads)."""
    d = int(hidden_dim)
    m = int(msg_dim)
    ffn = int(ffn_dim)
    jh = int(j_head_hidden)
    gb = int(global_ctx_bottleneck)
    r = int(j_low_rank)
    r_phy = int(hopfield_rank)
    sym_r = (r * (r + 1)) // 2
    anti_r = (r * (r - 1)) // 2

    specs: list[TensorSpec] = []
    specs.extend(_lin_specs("node_proj", d, int(node_in_dim), True))
    specs.extend(_ln_specs("node_ln", d))
    specs.extend(_lin_specs("edge_proj", d, int(edge_in_dim), True))
    specs.extend(_ln_specs("edge_ln", d))

    for l in range(int(num_layers)):
        specs.extend(_mpnn_layer_specs(f"layers.{l}", d, m, ffn, gb))

    specs.extend(_ln_specs("out_node_ln", d))
    specs.extend(_ln_specs("out_edge_ln", d))
    specs.extend(_lin_specs("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(_lin_specs("head_j1", jh, d, True))

    # Low-rank r=8 local bilinear Potts
    specs.append(TensorSpec("j_u_dc", NUM_AA_CHANNELS * r, raw_shape=(NUM_AA_CHANNELS, r)))
    specs.extend(_lin_specs("head_c_sym", sym_r, jh, True))
    if anti_r > 0:
        specs.extend(_lin_specs("head_c_anti", anti_r, jh, False))

    # Global Rank-8 Hopfield / RBM mode
    specs.extend(_lin_specs("head_hopfield", NUM_AA_CHANNELS * r_phy, d, True))
    specs.append(TensorSpec("hopfield_gamma", r_phy, raw_shape=(r_phy,)))

    # Indel heads
    specs.extend(_lin_specs("head_indel_hmm", NUM_INDEL_HMM_CHANNELS, d, True))
    specs.extend(_lin_specs("head_ins_aa", NUM_AA_CHANNELS, d, True))

    # 1. Discrete-Gamma4 Heterotachy Reversible CTMC skip
    specs.append(TensorSpec("pssm_shell_logits", NUM_PHYLO_SHELLS_V4, raw_shape=(NUM_PHYLO_SHELLS_V4,)))
    specs.extend(_lin_specs("pssm_gate_fc1", int(pssm_skip_hidden), PVVEP05_EVO_SKIP_GATE_IN_DIM, True))
    specs.extend(_lin_specs("pssm_gate_fc2", 1, int(pssm_skip_hidden), True))
    specs.append(TensorSpec("ctmc_v", NUM_AA_CHANNELS * NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS, NUM_AA_CHANNELS)))
    specs.append(TensorSpec("ctmc_lambda", NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS,)))
    specs.append(TensorSpec("ctmc_pi", NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS,)))
    specs.append(TensorSpec("ctmc_gamma_rates", 4, raw_shape=(4,)))
    specs.append(TensorSpec("ctmc_tau", 3, raw_shape=(3,)))

    # 2. Clade skip
    specs.extend(_lin_specs("clade_gate_fc1", int(clade_skip_hidden), PVVEP05_EVO_SKIP_GATE_IN_DIM, True))
    specs.extend(_lin_specs("clade_gate_fc2", 2, int(clade_skip_hidden), True))

    # 3. Boltzmann-LOO + E_ind skip
    specs.extend(_lin_specs("boltz_gate_fc1", int(boltz_skip_hidden), PVVEP05_EVO_SKIP_GATE_IN_DIM, True))
    specs.extend(_lin_specs("boltz_gate_fc2", 3, int(boltz_skip_hidden), True))

    # 4. Optional Arm B GaussDCA pairwise skip
    if use_gauss_dca_skip:
        specs.extend(_lin_specs("gauss_dca_gate_fc1", int(gauss_dca_skip_hidden), PVVEP05_EVO_SKIP_GATE_IN_DIM, True))
        specs.extend(_lin_specs("gauss_dca_gate_fc2", 1, int(gauss_dca_skip_hidden), True))

    return tuple(specs)


def _prepare_evo_v4_export_state_dict(
    raw_sd: dict[str, np.ndarray],
    *,
    use_gauss_dca_skip: bool,
    drop_hopfield: bool = False,
) -> dict[str, np.ndarray]:
    """Converts training `EvoTowerV4` state dict to inference-only `PVVEP04` export dict (`fp64`-eigh CTMC, 0 aux)."""
    sd: dict[str, np.ndarray] = {}
    for k, v in raw_sd.items():
        if _is_aux_key(k):
            continue
        sd[k] = np.asarray(v, dtype=np.float32)

    # Pre-zero-sum j_u -> j_u_dc
    if "j_u" in sd:
        u_raw = sd.pop("j_u").astype(np.float32)
        sd["j_u_dc"] = (u_raw - u_raw.mean(axis=0, keepdims=True)).astype(np.float32)

    # Softplus hopfield_gamma_raw -> hopfield_gamma (or exact 0.0 when Hopfield is training-only clade de-confounder)
    if "hopfield_gamma_raw" in sd:
        g_raw = sd.pop("hopfield_gamma_raw").astype(np.float64)
        if drop_hopfield:
            sd["hopfield_gamma"] = np.zeros_like(g_raw, dtype=np.float32)
        else:
            sd["hopfield_gamma"] = np.where(g_raw > 20.0, g_raw, np.log1p(np.exp(g_raw))).astype(np.float32)
    elif drop_hopfield and "hopfield_gamma" in sd:
        sd["hopfield_gamma"] = np.zeros_like(sd["hopfield_gamma"], dtype=np.float32)

    # Exact fp64-eigh CTMC spectral decomposition + Yang (1994) discrete Gamma4 rates
    pi_logits = sd.pop("ctmc_pi_logits").astype(np.float64)
    s_raw = sd.pop("ctmc_s_raw_sym").astype(np.float64)
    alpha_raw = float(np.asarray(sd.pop("ctmc_alpha_raw")).reshape(()))
    tau_arr = sd["ctmc_tau"].astype(np.float32).reshape(3)
    sd["ctmc_tau"] = tau_arr

    pi_shift = pi_logits - np.max(pi_logits)
    pi_exp = np.exp(pi_shift)
    pi64 = np.maximum(pi_exp / np.sum(pi_exp), 1.0e-6)
    pi64 /= np.sum(pi64)

    s_pos = np.maximum(np.where(s_raw > 20.0, s_raw, np.log1p(np.exp(s_raw))), 1.0e-6)
    s_mat = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float64)
    triu_r, triu_c = np.triu_indices(NUM_AA_CHANNELS, k=1)
    s_mat[triu_r, triu_c] = s_pos
    s_mat[triu_c, triu_r] = s_pos

    q_off = s_mat * pi64[None, :]
    q_diag = -q_off.sum(axis=1)
    rate = max(-float(np.sum(pi64 * q_diag)), 1.0e-6)
    sqrt_pi = np.sqrt(pi64)
    m_mat = (sqrt_pi[:, None] * s_mat * sqrt_pi[None, :]) / rate + np.diag(q_diag / rate)
    m_mat = 0.5 * (m_mat + m_mat.T)
    lam64, v64 = np.linalg.eigh(m_mat)
    lam64 = np.minimum(lam64, 0.0)

    alpha = (alpha_raw if alpha_raw > 20.0 else math.log1p(math.exp(alpha_raw))) + 0.1
    rates64 = compute_yang_gamma4_rates_numpy(alpha)

    sd["ctmc_v"] = np.ascontiguousarray(v64, dtype=np.float32)
    sd["ctmc_lambda"] = np.ascontiguousarray(lam64, dtype=np.float32)
    sd["ctmc_pi"] = np.ascontiguousarray(pi64, dtype=np.float32)
    sd["ctmc_gamma_rates"] = np.ascontiguousarray(rates64, dtype=np.float32)

    if not use_gauss_dca_skip:
        for k in list(sd.keys()):
            if k.startswith("gauss_dca_gate_"):
                sd.pop(k, None)
    return sd


@dataclass(frozen=True)
class Pvvep05Header:
    """Clean-break 512-byte 64B-aligned `PVVEP05` header (`Struct3dTowerV3` 80D + `EvoTowerV4` 238D)."""

    flags: int
    payload_offset: int
    payload_bytes: int
    s3d_payload_offset: int
    s3d_member_stride_bytes: int
    evo_payload_offset: int
    evo_member_stride_bytes: int
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes
    # Struct3dTowerV3 block [104..184)
    num_members_3d: int
    s3d_hidden_dim: int
    s3d_msg_dim: int
    s3d_ffn_dim: int
    s3d_j_head_hidden: int
    s3d_global_ctx_bottleneck: int
    s3d_num_layers: int
    s3d_k_neighbors: int
    s3d_partner_k_neighbors: int
    s3d_max_partner_nodes: int
    s3d_num_rbf: int
    s3d_max_rel_pos: int
    s3d_node_in_dim: int
    s3d_edge_in_dim: int
    s3d_num_indel_hmm_channels: int
    s3d_aux_exported: int
    s3d_rbf_d_min: float
    s3d_rbf_d_max: float
    s3d_partner_cutoff_angstrom: float
    s3d_ln_eps: float
    # EvoTowerV4 block [184..292)
    num_members_evo: int
    evo_hidden_dim: int
    evo_msg_dim: int
    evo_ffn_dim: int
    evo_j_head_hidden: int
    evo_global_ctx_bottleneck: int
    evo_num_layers: int
    evo_k_neighbors: int
    evo_node_in_dim: int
    evo_edge_in_dim: int
    evo_max_rel_pos: int
    evo_j_low_rank: int
    evo_hopfield_rank: int
    evo_pssm_skip_hidden: int
    evo_clade_skip_hidden: int
    evo_boltz_skip_hidden: int
    evo_gauss_dca_skip_hidden: int
    evo_aux_exported: int
    evo_ln_eps: float
    evo_pssm_skip_eps: float
    evo_pssm_skip_max_scale: float
    evo_clade_skip_max_scale: float
    evo_boltz_skip_max_scale: float
    evo_gauss_dca_skip_max_scale: float
    evo_ctmc_k: float
    evo_js_shrink_k: float
    evo_reserved_f32: float
    # Fusion & S2 Indel block [292..332)
    ensemble_combine_mode: int
    weight_dtype: int
    indel_reg_half_win: int
    fusion_weight: float
    neff_ramp_k: float
    rms_eps: float
    rms_min_scale: float
    fusion_cons_lambda: float
    boltz_wt_gamma0: float
    indel_reg_beta: float
    # PVVEP05 Hierarchical 3-Pillar Fusion & Gating block [332..360)
    fusion_gemme_alpha_max: float = PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX
    fusion_gemme_neff_mid: float = PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID
    fusion_gemme_gap_power: float = PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER
    fusion_phys_ddg_alpha: float = PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA
    fusion_msa_ic_floor: float = PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR
    fusion_afdb_pack_k: float = PVVEP05_DEFAULT_FUSION_AFDB_PACK_K
    default_indel_mode: int = PVVEP05_DEFAULT_INDEL_MODE

    @property
    def has_struct3d(self) -> bool:
        return (self.flags & PVVEP05_FLAG_HAS_STRUCT3D) != 0

    @property
    def has_evo(self) -> bool:
        return (self.flags & PVVEP05_FLAG_HAS_EVO) != 0

    @property
    def evo_use_gauss_dca_skip(self) -> bool:
        return (self.flags & PVVEP05_FLAG_EVO_USE_GAUSS_DCA_SKIP) != 0

    def pack(self) -> bytes:
        raw_zero_crc = _PVVEP05_HEADER_STRUCT.pack(
            PVVEP05_MAGIC,
            PVVEP05_VERSION,
            self.flags,
            self.payload_offset,
            self.payload_bytes,
            self.s3d_payload_offset,
            self.s3d_member_stride_bytes,
            self.evo_payload_offset,
            self.evo_member_stride_bytes,
            self.payload_crc32c,
            0,
            self.payload_sha256,
            self.num_members_3d,
            self.s3d_hidden_dim,
            self.s3d_msg_dim,
            self.s3d_ffn_dim,
            self.s3d_j_head_hidden,
            self.s3d_global_ctx_bottleneck,
            self.s3d_num_layers,
            self.s3d_k_neighbors,
            self.s3d_partner_k_neighbors,
            self.s3d_max_partner_nodes,
            self.s3d_num_rbf,
            self.s3d_max_rel_pos,
            self.s3d_node_in_dim,
            self.s3d_edge_in_dim,
            self.s3d_num_indel_hmm_channels,
            self.s3d_aux_exported,
            self.s3d_rbf_d_min,
            self.s3d_rbf_d_max,
            self.s3d_partner_cutoff_angstrom,
            self.s3d_ln_eps,
            self.num_members_evo,
            self.evo_hidden_dim,
            self.evo_msg_dim,
            self.evo_ffn_dim,
            self.evo_j_head_hidden,
            self.evo_global_ctx_bottleneck,
            self.evo_num_layers,
            self.evo_k_neighbors,
            self.evo_node_in_dim,
            self.evo_edge_in_dim,
            self.evo_max_rel_pos,
            self.evo_j_low_rank,
            self.evo_hopfield_rank,
            self.evo_pssm_skip_hidden,
            self.evo_clade_skip_hidden,
            self.evo_boltz_skip_hidden,
            self.evo_gauss_dca_skip_hidden,
            self.evo_aux_exported,
            self.evo_ln_eps,
            self.evo_pssm_skip_eps,
            self.evo_pssm_skip_max_scale,
            self.evo_clade_skip_max_scale,
            self.evo_boltz_skip_max_scale,
            self.evo_gauss_dca_skip_max_scale,
            self.evo_ctmc_k,
            self.evo_js_shrink_k,
            self.evo_reserved_f32,
            self.ensemble_combine_mode,
            self.weight_dtype,
            self.indel_reg_half_win,
            self.fusion_weight,
            self.neff_ramp_k,
            self.rms_eps,
            self.rms_min_scale,
            self.fusion_cons_lambda,
            self.boltz_wt_gamma0,
            self.indel_reg_beta,
            self.fusion_gemme_alpha_max,
            self.fusion_gemme_neff_mid,
            self.fusion_gemme_gap_power,
            self.fusion_phys_ddg_alpha,
            self.fusion_msa_ic_floor,
            self.fusion_afdb_pack_k,
            self.default_indel_mode,
            _ZERO_RESERVED_152,
        )
        h_crc = crc32c(raw_zero_crc[:68] + raw_zero_crc[72:])
        return raw_zero_crc[:68] + struct.pack("<I", h_crc) + raw_zero_crc[72:]

    @classmethod
    def unpack_and_validate(cls, data: bytes | memoryview) -> Pvvep05Header:
        if len(data) < PVVEP05_HEADER_BYTES:
            raise ValueError(f"PVVEP05 header truncated: {len(data)} < {PVVEP05_HEADER_BYTES}")
        raw = bytes(data[:PVVEP05_HEADER_BYTES])
        vals = _PVVEP05_HEADER_STRUCT.unpack(raw)
        magic, ver, flags = vals[0], vals[1], vals[2]
        if magic != PVVEP05_MAGIC:
            raise ValueError(f"Invalid PVVEP05 magic: {magic!r}")
        if ver != PVVEP05_VERSION:
            raise ValueError(f"Unsupported PVVEP05 version: {ver} (expected {PVVEP05_VERSION})")
        if (flags & ~PVVEP05_KNOWN_FLAGS_MASK) != 0:
            raise ValueError(f"Unknown PVVEP05 flags bits: {flags:#x} (known={PVVEP05_KNOWN_FLAGS_MASK:#x})")
        reserved = vals[-1]
        if any(b != 0 for b in reserved):
            raise ValueError("PVVEP05 header reserved tail [360..512) contains non-zero bytes")
        h_crc_stored = int(vals[10])
        h_crc_calc = crc32c(raw[:68] + raw[72:])
        if h_crc_stored != h_crc_calc:
            raise ValueError(f"PVVEP05 header CRC-32C mismatch: stored={h_crc_stored:#x}, calc={h_crc_calc:#x}")

        hdr = cls(
            flags=int(flags),
            payload_offset=int(vals[3]),
            payload_bytes=int(vals[4]),
            s3d_payload_offset=int(vals[5]),
            s3d_member_stride_bytes=int(vals[6]),
            evo_payload_offset=int(vals[7]),
            evo_member_stride_bytes=int(vals[8]),
            payload_crc32c=int(vals[9]),
            header_crc32c=h_crc_stored,
            payload_sha256=bytes(vals[11]),
            num_members_3d=int(vals[12]),
            s3d_hidden_dim=int(vals[13]),
            s3d_msg_dim=int(vals[14]),
            s3d_ffn_dim=int(vals[15]),
            s3d_j_head_hidden=int(vals[16]),
            s3d_global_ctx_bottleneck=int(vals[17]),
            s3d_num_layers=int(vals[18]),
            s3d_k_neighbors=int(vals[19]),
            s3d_partner_k_neighbors=int(vals[20]),
            s3d_max_partner_nodes=int(vals[21]),
            s3d_num_rbf=int(vals[22]),
            s3d_max_rel_pos=int(vals[23]),
            s3d_node_in_dim=int(vals[24]),
            s3d_edge_in_dim=int(vals[25]),
            s3d_num_indel_hmm_channels=int(vals[26]),
            s3d_aux_exported=int(vals[27]),
            s3d_rbf_d_min=float(vals[28]),
            s3d_rbf_d_max=float(vals[29]),
            s3d_partner_cutoff_angstrom=float(vals[30]),
            s3d_ln_eps=float(vals[31]),
            num_members_evo=int(vals[32]),
            evo_hidden_dim=int(vals[33]),
            evo_msg_dim=int(vals[34]),
            evo_ffn_dim=int(vals[35]),
            evo_j_head_hidden=int(vals[36]),
            evo_global_ctx_bottleneck=int(vals[37]),
            evo_num_layers=int(vals[38]),
            evo_k_neighbors=int(vals[39]),
            evo_node_in_dim=int(vals[40]),
            evo_edge_in_dim=int(vals[41]),
            evo_max_rel_pos=int(vals[42]),
            evo_j_low_rank=int(vals[43]),
            evo_hopfield_rank=int(vals[44]),
            evo_pssm_skip_hidden=int(vals[45]),
            evo_clade_skip_hidden=int(vals[46]),
            evo_boltz_skip_hidden=int(vals[47]),
            evo_gauss_dca_skip_hidden=int(vals[48]),
            evo_aux_exported=int(vals[49]),
            evo_ln_eps=float(vals[50]),
            evo_pssm_skip_eps=float(vals[51]),
            evo_pssm_skip_max_scale=float(vals[52]),
            evo_clade_skip_max_scale=float(vals[53]),
            evo_boltz_skip_max_scale=float(vals[54]),
            evo_gauss_dca_skip_max_scale=float(vals[55]),
            evo_ctmc_k=float(vals[56]),
            evo_js_shrink_k=float(vals[57]),
            evo_reserved_f32=float(vals[58]),
            ensemble_combine_mode=int(vals[59]),
            weight_dtype=int(vals[60]),
            indel_reg_half_win=int(vals[61]),
            fusion_weight=float(vals[62]),
            neff_ramp_k=float(vals[63]),
            rms_eps=float(vals[64]),
            rms_min_scale=float(vals[65]),
            fusion_cons_lambda=float(vals[66]),
            boltz_wt_gamma0=float(vals[67]),
            indel_reg_beta=float(vals[68]),
            fusion_gemme_alpha_max=float(vals[69]),
            fusion_gemme_neff_mid=float(vals[70]),
            fusion_gemme_gap_power=float(vals[71]),
            fusion_phys_ddg_alpha=float(vals[72]),
            fusion_msa_ic_floor=float(vals[73]),
            fusion_afdb_pack_k=float(vals[74]),
            default_indel_mode=int(vals[75]),
        )
        if hdr.payload_offset != PVVEP05_HEADER_BYTES:
            raise ValueError(f"PVVEP05 payload_offset must be {PVVEP05_HEADER_BYTES}, got {hdr.payload_offset}")
        if (hdr.payload_bytes % PVVEP05_ALIGN) != 0:
            raise ValueError(f"PVVEP05 payload_bytes {hdr.payload_bytes} not 64B-aligned")
        if hdr.payload_offset + hdr.payload_bytes > PVVEP05_MAX_FILE_BYTES:
            raise ValueError(
                f"PVVEP05 total file size {hdr.payload_offset + hdr.payload_bytes} B exceeds 16 MiB ceiling ({PVVEP05_MAX_FILE_BYTES} B)"
            )
        if hdr.s3d_aux_exported != 0 or hdr.evo_aux_exported != 0:
            raise ValueError(f"PVVEP05 forbids exported aux heads (s3d={hdr.s3d_aux_exported}, evo={hdr.evo_aux_exported})")
        if hdr.evo_reserved_f32 != 0.0:
            raise ValueError(f"PVVEP05 evo_reserved_f32 must be 0.0, got {hdr.evo_reserved_f32}")
        if hdr.ensemble_combine_mode != PVVEP05_ENSEMBLE_MEAN_POTTS:
            raise ValueError(f"Unsupported PVVEP05 ensemble_combine_mode={hdr.ensemble_combine_mode}")
        if hdr.weight_dtype != PVVEP05_WEIGHT_DTYPE_FP32_BLIS:
            raise ValueError(f"Unsupported PVVEP05 weight_dtype={hdr.weight_dtype}")
        if not (hdr.has_struct3d or hdr.has_evo):
            raise ValueError("PVVEP05 must contain at least one tower (HAS_STRUCT3D or HAS_EVO)")
        if hdr.has_struct3d:
            if not (1 <= hdr.num_members_3d <= PVVEP05_MAX_MEMBERS):
                raise ValueError(f"Invalid num_members_3d={hdr.num_members_3d}")
            if hdr.s3d_node_in_dim != PVVEP05_STRUCT3D_NODE_IN_DIM:
                raise ValueError(
                    f"Invalid PVVEP05 s3d_node_in_dim={hdr.s3d_node_in_dim} (expected {PVVEP05_STRUCT3D_NODE_IN_DIM})"
                )
            exp_s3d_edge = compute_pvvep05_struct3d_edge_in_dim(hdr.s3d_num_rbf, hdr.s3d_max_rel_pos)
            if hdr.s3d_edge_in_dim != exp_s3d_edge:
                raise ValueError(f"Invalid s3d_edge_in_dim={hdr.s3d_edge_in_dim} (expected {exp_s3d_edge})")
        elif hdr.num_members_3d != 0 or hdr.s3d_payload_offset != 0 or hdr.s3d_member_stride_bytes != 0:
            raise ValueError("PVVEP05 HAS_STRUCT3D=0 requires zero s3d counts/offsets")
        if hdr.has_evo:
            if not (1 <= hdr.num_members_evo <= PVVEP05_MAX_MEMBERS):
                raise ValueError(f"Invalid num_members_evo={hdr.num_members_evo}")
            if hdr.evo_node_in_dim != PVVEP05_EVO_NODE_IN_DIM:
                raise ValueError(f"Invalid evo_node_in_dim={hdr.evo_node_in_dim}")
            exp_edge = compute_pvvep05_evo_edge_in_dim(hdr.evo_max_rel_pos)
            if hdr.evo_edge_in_dim != exp_edge:
                raise ValueError(f"Invalid evo_edge_in_dim={hdr.evo_edge_in_dim} (expected {exp_edge})")
            if hdr.evo_j_low_rank < 1 or hdr.evo_hopfield_rank < 1:
                raise ValueError(f"Invalid evo ranks j={hdr.evo_j_low_rank}, hop={hdr.evo_hopfield_rank}")
        elif hdr.num_members_evo != 0 or hdr.evo_payload_offset != 0 or hdr.evo_member_stride_bytes != 0 or hdr.evo_use_gauss_dca_skip:
            raise ValueError("PVVEP05 HAS_EVO=0 requires zero evo counts/offsets/flags")
        if (not math.isfinite(hdr.fusion_cons_lambda)) or not (0.0 <= hdr.fusion_cons_lambda <= 1.0):
            raise ValueError(f"fusion_cons_lambda out of [0, 1]: {hdr.fusion_cons_lambda}")
        if (not math.isfinite(hdr.boltz_wt_gamma0)) or hdr.boltz_wt_gamma0 < 0.0:
            raise ValueError(f"boltz_wt_gamma0 must be finite >= 0: {hdr.boltz_wt_gamma0}")
        if (not math.isfinite(hdr.indel_reg_beta)) or hdr.indel_reg_beta <= 0.0:
            raise ValueError(f"indel_reg_beta must be finite > 0: {hdr.indel_reg_beta}")
        # Validate [332..360) PVVEP05 Hierarchical 3-Pillar Fusion & Gating block
        if (not math.isfinite(hdr.fusion_gemme_alpha_max)) or not (0.0 <= hdr.fusion_gemme_alpha_max <= 1.0):
            raise ValueError(f"fusion_gemme_alpha_max must be finite in [0, 1]: {hdr.fusion_gemme_alpha_max}")
        if (not math.isfinite(hdr.fusion_gemme_neff_mid)) or hdr.fusion_gemme_neff_mid <= 0.0:
            raise ValueError(f"fusion_gemme_neff_mid must be finite > 0: {hdr.fusion_gemme_neff_mid}")
        if (not math.isfinite(hdr.fusion_gemme_gap_power)) or hdr.fusion_gemme_gap_power < 0.0:
            raise ValueError(f"fusion_gemme_gap_power must be finite >= 0: {hdr.fusion_gemme_gap_power}")
        if (not math.isfinite(hdr.fusion_phys_ddg_alpha)) or not (0.0 <= hdr.fusion_phys_ddg_alpha <= 1.0):
            raise ValueError(f"fusion_phys_ddg_alpha must be finite in [0, 1]: {hdr.fusion_phys_ddg_alpha}")
        if (not math.isfinite(hdr.fusion_msa_ic_floor)) or not (0.0 <= hdr.fusion_msa_ic_floor <= 1.0):
            raise ValueError(f"fusion_msa_ic_floor must be finite in [0, 1]: {hdr.fusion_msa_ic_floor}")
        if (not math.isfinite(hdr.fusion_afdb_pack_k)) or hdr.fusion_afdb_pack_k < 0.0:
            raise ValueError(f"fusion_afdb_pack_k must be finite >= 0: {hdr.fusion_afdb_pack_k}")
        if hdr.default_indel_mode not in (
            PVVEP05_INDEL_MODE_PURE_POTTS,
            PVVEP05_INDEL_MODE_HYBRID_S2,
            PVVEP05_INDEL_MODE_UNIFIED_MDI,
        ):
            raise ValueError(f"Invalid PVVEP05 default_indel_mode={hdr.default_indel_mode} (expected 0, 1, or 2)")
        return hdr

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "format": "PVVEP05",
            "version": PVVEP05_VERSION,
            "flags": self.flags,
            "has_struct3d": self.has_struct3d,
            "has_evo": self.has_evo,
            "evo_use_gauss_dca_skip": self.evo_use_gauss_dca_skip,
            "payload_offset": self.payload_offset,
            "payload_bytes": self.payload_bytes,
            "s3d_payload_offset": self.s3d_payload_offset,
            "s3d_member_stride_bytes": self.s3d_member_stride_bytes,
            "evo_payload_offset": self.evo_payload_offset,
            "evo_member_stride_bytes": self.evo_member_stride_bytes,
            "payload_crc32c": self.payload_crc32c,
            "header_crc32c": self.header_crc32c,
            "payload_sha256_hex": self.payload_sha256.hex(),
            "num_members_3d": self.num_members_3d,
            "s3d_hidden_dim": self.s3d_hidden_dim,
            "s3d_num_layers": self.s3d_num_layers,
            "s3d_node_in_dim": self.s3d_node_in_dim,
            "s3d_edge_in_dim": self.s3d_edge_in_dim,
            "num_members_evo": self.num_members_evo,
            "evo_hidden_dim": self.evo_hidden_dim,
            "evo_num_layers": self.evo_num_layers,
            "evo_node_in_dim": self.evo_node_in_dim,
            "evo_edge_in_dim": self.evo_edge_in_dim,
            "evo_j_low_rank": self.evo_j_low_rank,
            "evo_hopfield_rank": self.evo_hopfield_rank,
            "evo_ctmc_k": self.evo_ctmc_k,
            "evo_js_shrink_k": self.evo_js_shrink_k,
            "fusion_weight": self.fusion_weight,
            "neff_ramp_k": self.neff_ramp_k,
            "rms_eps": self.rms_eps,
            "rms_min_scale": self.rms_min_scale,
            "fusion_cons_lambda": self.fusion_cons_lambda,
            "boltz_wt_gamma0": self.boltz_wt_gamma0,
            "indel_reg_beta": self.indel_reg_beta,
            "indel_reg_half_win": self.indel_reg_half_win,
            "fusion_gemme_alpha_max": self.fusion_gemme_alpha_max,
            "fusion_gemme_neff_mid": self.fusion_gemme_neff_mid,
            "fusion_gemme_gap_power": self.fusion_gemme_gap_power,
            "fusion_phys_ddg_alpha": self.fusion_phys_ddg_alpha,
            "fusion_msa_ic_floor": self.fusion_msa_ic_floor,
            "fusion_afdb_pack_k": self.fusion_afdb_pack_k,
            "default_indel_mode": self.default_indel_mode,
            "s3d_aux_exported": self.s3d_aux_exported,
            "evo_aux_exported": self.evo_aux_exported,
        }


class MmapPvvep05Model:
    """Zero-copy mmap reader & verifier for clean-break `PVVEP05` dual-tower binaries (zero PyTorch dep)."""

    def __init__(self, path: str | Path, *, verify_checksums: bool = True) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self._closed = False
        self.s3d_members: tuple[PvvepMemberView, ...] = ()
        self.evo_members: tuple[PvvepMemberView, ...] = ()
        try:
            file_size = os.fstat(self._fh.fileno()).st_size
            if file_size < PVVEP05_HEADER_BYTES:
                raise ValueError(f"{self.path}: file too short ({file_size} B < {PVVEP05_HEADER_BYTES} B)")
            mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mm = mm
            view = memoryview(mm)
            try:
                self.header = Pvvep05Header.unpack_and_validate(view)
                expected_size = self.header.payload_offset + self.header.payload_bytes
                if file_size != expected_size:
                    raise ValueError(f"{self.path}: file length {file_size} != expected {expected_size}")
                if verify_checksums:
                    payload_mv = view[self.header.payload_offset : expected_size]
                    p_crc = crc32c(payload_mv)
                    if p_crc != self.header.payload_crc32c:
                        raise ValueError(
                            f"{self.path}: payload CRC-32C mismatch (stored={self.header.payload_crc32c:#x}, calc={p_crc:#x})"
                        )
                    p_sha = hashlib.sha256(payload_mv).digest()
                    if p_sha != self.header.payload_sha256:
                        raise ValueError(f"{self.path}: payload SHA-256 mismatch")

                if self.header.has_struct3d:
                    s3d_specs = _tensor_specs_for_pvvep02_struct3d(
                        hidden_dim=self.header.s3d_hidden_dim,
                        msg_dim=self.header.s3d_msg_dim,
                        ffn_dim=self.header.s3d_ffn_dim,
                        j_head_hidden=self.header.s3d_j_head_hidden,
                        global_ctx_bottleneck=self.header.s3d_global_ctx_bottleneck,
                        num_layers=self.header.s3d_num_layers,
                        node_in_dim=self.header.s3d_node_in_dim,
                        edge_in_dim=self.header.s3d_edge_in_dim,
                    )
                    _, s3d_stride = compute_member_layout(s3d_specs)
                    if s3d_stride != self.header.s3d_member_stride_bytes:
                        raise ValueError(
                            f"{self.path}: s3d_member_stride_bytes {self.header.s3d_member_stride_bytes} != expected {s3d_stride}"
                        )
                    s3d_list: list[PvvepMemberView] = []
                    for m_idx in range(self.header.num_members_3d):
                        base = self.header.s3d_payload_offset + m_idx * s3d_stride
                        s3d_list.append(
                            _read_member_view(
                                mm,
                                view,
                                base,
                                s3d_stride,
                                s3d_specs,
                                self.path.name,
                                f"struct3d member {m_idx}",
                            )
                        )
                    self.s3d_members = tuple(s3d_list)

                if self.header.has_evo:
                    evo_specs = _tensor_specs_for_pvvep05_evo(
                        hidden_dim=self.header.evo_hidden_dim,
                        msg_dim=self.header.evo_msg_dim,
                        ffn_dim=self.header.evo_ffn_dim,
                        j_head_hidden=self.header.evo_j_head_hidden,
                        global_ctx_bottleneck=self.header.evo_global_ctx_bottleneck,
                        num_layers=self.header.evo_num_layers,
                        node_in_dim=self.header.evo_node_in_dim,
                        edge_in_dim=self.header.evo_edge_in_dim,
                        j_low_rank=self.header.evo_j_low_rank,
                        hopfield_rank=self.header.evo_hopfield_rank,
                        pssm_skip_hidden=self.header.evo_pssm_skip_hidden,
                        clade_skip_hidden=self.header.evo_clade_skip_hidden,
                        boltz_skip_hidden=self.header.evo_boltz_skip_hidden,
                        use_gauss_dca_skip=self.header.evo_use_gauss_dca_skip,
                        gauss_dca_skip_hidden=self.header.evo_gauss_dca_skip_hidden,
                    )
                    _, evo_stride = compute_member_layout(evo_specs)
                    if evo_stride != self.header.evo_member_stride_bytes:
                        raise ValueError(
                            f"{self.path}: evo_member_stride_bytes {self.header.evo_member_stride_bytes} != expected {evo_stride}"
                        )
                    evo_list: list[PvvepMemberView] = []
                    for m_idx in range(self.header.num_members_evo):
                        base = self.header.evo_payload_offset + m_idx * evo_stride
                        evo_list.append(
                            _read_member_view(
                                mm,
                                view,
                                base,
                                evo_stride,
                                evo_specs,
                                self.path.name,
                                f"evo member {m_idx}",
                            )
                        )
                    self.evo_members = tuple(evo_list)
            finally:
                view.release()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.s3d_members = ()
            self.evo_members = ()
            if not self._fh.closed:
                self._fh.close()
            if self._mm is not None and not self._mm.closed:
                try:
                    self._mm.close()
                except BufferError:
                    pass
            self._mm = None

    def __enter__(self) -> MmapPvvep05Model:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def compute_evo_v4_edge_features_numpy(
    nbr_idx: np.ndarray,  # [L, K] int
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
    apc_mi_val: np.ndarray,  # [L, K] float32
    gauss_dca_frob: np.ndarray,  # [L, K] float32
    is_local_seq: np.ndarray,  # [L, K] float32
    *,
    max_rel_pos: int = 32,
) -> np.ndarray:
    """Pure-NumPy fp32 `EvoTowerV4` edge features `[L, K, 71]` matching `compute_evo_v4_edge_features_torch`."""
    seq_len, k = nbr_idx.shape
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)
    safe_j = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))
    n_pos_bins = 2 * int(max_rel_pos) + 1
    rel_pos = np.clip(safe_j - np.arange(seq_len, dtype=np.int64)[:, None], -max_rel_pos, max_rel_pos) + max_rel_pos
    rel_onehot = np.zeros((seq_len, k, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(seq_len), np.arange(k), indexing="ij")
    rel_onehot[ii, kk, rel_pos] = em_f

    apc_clean = np.where(em, np.asarray(apc_mi_val, dtype=np.float32), np.float32(0.0))
    has_apc = ((apc_clean > 0.0) & em).astype(np.float32)
    gdca_clean = np.where(em, np.asarray(gauss_dca_frob, dtype=np.float32), np.float32(0.0))
    has_gdca = ((gdca_clean > 0.0) & em).astype(np.float32)
    local_f = np.where(em, np.asarray(is_local_seq, dtype=np.float32), np.float32(0.0))
    is_recip = ((np.asarray(rev_edge_slot, dtype=np.int64) >= 0) & em).astype(np.float32)
    scalars = np.stack([apc_clean, has_apc, gdca_clean, has_gdca, local_f, is_recip], axis=-1).astype(np.float32)
    return np.concatenate([rel_onehot, scalars], axis=-1).astype(np.float32)


def _softplus_f32_numpy(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 20.0, x64, np.log1p(np.exp(x64))).astype(np.float32)


def _compute_active_tier_neff_v4_numpy(node_feat: np.ndarray) -> tuple[np.ndarray, float]:
    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len = int(nf32.shape[0])
    has_col = nf32[:, 115] > 0.5
    raw_log = np.where(has_col, np.clip(nf32[:, 110], np.float32(0.0), np.float32(2.0)), np.float32(0.0))
    neff_col = np.where(has_col, np.expm1(np.float32(6.0) * raw_log), np.float32(0.0)).astype(np.float32)
    neff_prot = float(np.max(neff_col)) if seq_len > 0 else 0.0
    return neff_col, neff_prot


def _infer_single_pvvep05_evo_member_numpy(
    member: PvvepMemberView,
    hdr: Pvvep05Header,
    node_feat: np.ndarray,  # [L, 238]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
    apc_mi_val: np.ndarray,  # [L, K] float32
    gauss_dca_frob: np.ndarray,  # [L, K] float32
    is_local_seq: np.ndarray,  # [L, K] float32
    *,
    gdca_u: np.ndarray | None = None,
    gdca_v: np.ndarray | None = None,
    gdca_k_fwd: np.ndarray | None = None,
    gdca_k_rev: np.ndarray | None = None,
    gdca_j: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy single-member `EvoTowerV4` inference -> `(h_i, J_ij, hop_w, hop_gamma_eff, indel_hmm, ins_aa)`."""
    t = member.tensors
    d = hdr.evo_hidden_dim
    m = hdr.evo_msg_dim
    ffn = hdr.evo_ffn_dim
    jh = hdr.evo_j_head_hidden
    gb = hdr.evo_global_ctx_bottleneck
    eps = hdr.evo_ln_eps
    r = hdr.evo_j_low_rank
    r_phy = hdr.evo_hopfield_rank

    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len, k = nbr_idx.shape
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)[:, :, None]
    safe_nbr = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))
    deg = np.maximum(em.astype(np.float32).sum(axis=1, keepdims=True), np.float32(1.0))

    edge_in = compute_evo_v4_edge_features_numpy(
        nbr_idx=nbr_idx,
        edge_mask=em,
        rev_edge_slot=rev_edge_slot,
        apc_mi_val=apc_mi_val,
        gauss_dca_frob=gauss_dca_frob,
        is_local_seq=is_local_seq,
        max_rel_pos=hdr.evo_max_rel_pos,
    )
    h = _layer_norm_numpy(
        blis_linear_numpy(nf32, t["node_proj.weight"], t["node_proj.bias"], d, hdr.evo_node_in_dim),
        t["node_ln.weight"],
        t["node_ln.bias"],
        eps,
    )
    e = (
        _layer_norm_numpy(
            blis_linear_numpy(edge_in * em_f, t["edge_proj.weight"], t["edge_proj.bias"], d, hdr.evo_edge_in_dim),
            t["edge_ln.weight"],
            t["edge_ln.bias"],
            eps,
        )
        * em_f
    )

    for l in range(hdr.evo_num_layers):
        p = f"layers.{l}"
        h_n = _layer_norm_numpy(h, t[f"{p}.norm_node.weight"], t[f"{p}.norm_node.bias"], eps)
        e_n = _layer_norm_numpy(e, t[f"{p}.norm_edge.weight"], t[f"{p}.norm_edge.bias"], eps)

        m_self = blis_linear_numpy(h_n, t[f"{p}.w1_self.weight"], t[f"{p}.w1_self.bias"], m, d)[:, None, :]
        m_nbr = blis_linear_numpy(h_n, t[f"{p}.w1_nbr.weight"], None, m, d)[safe_nbr]
        m_edge = blis_linear_numpy(e_n, t[f"{p}.w1_edge.weight"], None, m, d)
        m_mid = _gelu_exact_numpy(
            blis_linear_numpy(_gelu_exact_numpy(m_self + m_nbr + m_edge), t[f"{p}.w2.weight"], t[f"{p}.w2.bias"], m, m)
        )
        m_val = blis_linear_numpy(m_mid, t[f"{p}.w3.weight"], t[f"{p}.w3.bias"], d, m)
        m_gate = _sigmoid_numpy(blis_linear_numpy(m_mid, t[f"{p}.w_gate.weight"], t[f"{p}.w_gate.bias"], d, m))
        dh = ((m_gate * m_val) * em_f).sum(axis=1) / deg
        h = (h + dh).astype(np.float32)

        g_mean = h.mean(axis=0, keepdims=True)
        g_max = h.max(axis=0, keepdims=True) if seq_len > 0 else np.zeros((1, d), dtype=np.float32)
        ctx = np.concatenate([g_mean, g_max], axis=-1)
        gc1 = blis_linear_numpy(ctx, t[f"{p}.global_ctx.fc1.weight"], t[f"{p}.global_ctx.fc1.bias"], gb, d * 2)
        gc1 = _gelu_exact_numpy(_layer_norm_numpy(gc1, t[f"{p}.global_ctx.ln.weight"], t[f"{p}.global_ctx.ln.bias"], eps))
        gc2 = blis_linear_numpy(gc1, t[f"{p}.global_ctx.fc2.weight"], t[f"{p}.global_ctx.fc2.bias"], d * 2, gb)
        h = (h * (2.0 * _sigmoid_numpy(gc2[:, :d])) + gc2[:, d:]).astype(np.float32)

        h_ffn = _layer_norm_numpy(h, t[f"{p}.norm_ffn.weight"], t[f"{p}.norm_ffn.bias"], eps)
        h_ffn = _gelu_exact_numpy(blis_linear_numpy(h_ffn, t[f"{p}.ffn1.weight"], t[f"{p}.ffn1.bias"], ffn, d))
        h_ffn = blis_linear_numpy(h_ffn, t[f"{p}.ffn2.weight"], t[f"{p}.ffn2.bias"], d, ffn)
        h = (h + h_ffn).astype(np.float32)

        h_en = _layer_norm_numpy(h, t[f"{p}.norm_edge_node.weight"], t[f"{p}.norm_edge_node.bias"], eps)
        e_self = blis_linear_numpy(h_en, t[f"{p}.e1_self.weight"], t[f"{p}.e1_self.bias"], m, d)[:, None, :]
        e_nbr = blis_linear_numpy(h_en, t[f"{p}.e1_nbr.weight"], None, m, d)[safe_nbr]
        e_edge = blis_linear_numpy(e_n, t[f"{p}.e1_edge.weight"], None, m, d)
        de = blis_linear_numpy(_gelu_exact_numpy(e_self + e_nbr + e_edge), t[f"{p}.e2.weight"], t[f"{p}.e2.bias"], d, m)
        e = ((e + de) * em_f).astype(np.float32)

    h_out = _layer_norm_numpy(h, t["out_node_ln.weight"], t["out_node_ln.bias"], eps)
    e_out = _layer_norm_numpy(e, t["out_edge_ln.weight"], t["out_edge_ln.bias"], eps) * em_f

    neff_col, neff_prot = _compute_active_tier_neff_v4_numpy(nf32)
    s_j = float(neff_prot / (neff_prot + float(hdr.evo_js_shrink_k)))

    # Site field h_gnn + 3 analytical skips
    h_raw = blis_linear_numpy(h_out, t["head_h.weight"], t["head_h.bias"], NUM_AA_CHANNELS, d)
    h_gnn = (h_raw - h_raw.mean(axis=-1, keepdims=True)).astype(np.float32)

    sh_pres = nf32[:, 100:105] > 0.5
    pair_pres = (sh_pres[:, :-1] & sh_pres[:, 1:]).astype(np.float32)
    pair_cnt = np.maximum(pair_pres.sum(axis=-1, keepdims=True), np.float32(1.0))
    mean_jsd = (nf32[:, 117:121] * pair_pres).sum(axis=-1, keepdims=True) / pair_cnt
    mean_dh = (nf32[:, 121:125] * pair_pres).sum(axis=-1, keepdims=True) / pair_cnt
    gate_in = np.concatenate(
        [nf32[:, 105:110], nf32[:, 110:111], nf32[:, 111:112], nf32[:, 113:114], mean_jsd, mean_dh],
        axis=-1,
    ).astype(np.float32)

    has_col = nf32[:, 115] > 0.5
    # 1. Discrete-Gamma4 CTMC skip (fp64 spectral matvec!)
    shells_sqrt = nf32[:, :100].reshape(seq_len, NUM_PHYLO_SHELLS_V4, NUM_AA_CHANNELS)
    shells = np.maximum(shells_sqrt * shells_sqrt, np.float32(0.0))
    any_shell = sh_pres.any(axis=-1)
    active_ctmc = (has_col & any_shell).astype(np.float32)[:, None]

    sh_logits = np.broadcast_to(t["pssm_shell_logits"].astype(np.float32)[None, :], (seq_len, NUM_PHYLO_SHELLS_V4))
    masked_l = np.where(sh_pres, sh_logits, np.float32(-1.0e9))
    ex = np.exp((masked_l - masked_l.max(axis=-1, keepdims=True)).astype(np.float32))
    w_sh = (ex / ex.sum(axis=-1, keepdims=True)) * sh_pres.astype(np.float32)
    w_sh = w_sh / np.maximum(w_sh.sum(axis=-1, keepdims=True), np.float32(1.0e-8))
    p_bar = np.maximum((shells * w_sh[:, :, None]).sum(axis=1), np.float32(0.0))
    p_sum = p_bar.sum(axis=-1, keepdims=True)
    p_norm = np.where(p_sum > 1.0e-6, p_bar / np.maximum(p_sum, np.float32(1.0e-6)), np.float32(1.0 / NUM_AA_CHANNELS))

    gap_frac = np.clip(nf32[:, 113], np.float32(0.0), np.float32(1.0))
    neff_site = neff_col * (np.float32(1.0) - gap_frac)
    tau = t["ctmc_tau"].astype(np.float32)
    tau_scale = _softplus_f32_numpy(tau[0] + tau[1] * mean_jsd[:, 0] + tau[2] * mean_dh[:, 0])
    k_ctmc = np.float32(hdr.evo_ctmc_k)
    t_i = ((k_ctmc / (neff_site + k_ctmc)) * tau_scale).astype(np.float64)

    pi64 = t["ctmc_pi"].astype(np.float64)
    v64 = t["ctmc_v"].astype(np.float64)
    lam64 = t["ctmc_lambda"].astype(np.float64)
    rates64 = t["ctmc_gamma_rates"].astype(np.float64)
    x64 = p_norm.astype(np.float64) / np.sqrt(pi64)[None, :]
    x_tilde = x64 @ v64  # [L, 20]
    tr = t_i[:, None] * rates64[None, :]  # [L, 4]
    exp_avg = 0.25 * np.exp(tr[:, :, None] * lam64[None, None, :]).sum(axis=1)  # [L, 20]
    p_smooth = np.maximum(((x_tilde * exp_avg) @ v64.T) * np.sqrt(pi64)[None, :], 0.0).astype(np.float32)

    log_p = np.log(p_smooth + np.float32(hdr.evo_pssm_skip_eps))
    log_p_c = log_p - log_p.mean(axis=-1, keepdims=True)
    pg1 = _gelu_exact_numpy(
        blis_linear_numpy(gate_in, t["pssm_gate_fc1.weight"], t["pssm_gate_fc1.bias"], hdr.evo_pssm_skip_hidden, PVVEP05_EVO_SKIP_GATE_IN_DIM)
    )
    g_pssm = np.float32(hdr.evo_pssm_skip_max_scale) * _sigmoid_numpy(
        blis_linear_numpy(pg1, t["pssm_gate_fc2.weight"], t["pssm_gate_fc2.bias"], 1, hdr.evo_pssm_skip_hidden)
    )
    ctmc_skip = (g_pssm * log_p_c) * active_ctmc

    # 2. Clade skip
    c_jump = nf32[:, 129:149]
    c_depth = nf32[:, 149:169]
    act_j = (has_col & (np.abs(c_jump).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    act_d = (has_col & (np.abs(c_depth).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    cg1 = _gelu_exact_numpy(
        blis_linear_numpy(gate_in, t["clade_gate_fc1.weight"], t["clade_gate_fc1.bias"], hdr.evo_clade_skip_hidden, PVVEP05_EVO_SKIP_GATE_IN_DIM)
    )
    g_clade = np.float32(hdr.evo_clade_skip_max_scale) * np.tanh(
        blis_linear_numpy(cg1, t["clade_gate_fc2.weight"], t["clade_gate_fc2.bias"], 2, hdr.evo_clade_skip_hidden)
    ).astype(np.float32)
    clade_skip = (
        g_clade[:, 0:1] * ((c_jump - c_jump.mean(axis=-1, keepdims=True)) * act_j)
        + g_clade[:, 1:2] * ((c_depth - c_depth.mean(axis=-1, keepdims=True)) * act_d)
    )

    # 3. Boltzmann-LOO + E_ind skip
    b4 = nf32[:, 169:189]
    b16 = nf32[:, 189:209]
    e_ind = nf32[:, 209:229]
    act_b4 = (has_col & (np.abs(b4).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    act_b16 = (has_col & (np.abs(b16).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    act_ind = (has_col & (np.abs(e_ind).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    bg1 = _gelu_exact_numpy(
        blis_linear_numpy(gate_in, t["boltz_gate_fc1.weight"], t["boltz_gate_fc1.bias"], hdr.evo_boltz_skip_hidden, PVVEP05_EVO_SKIP_GATE_IN_DIM)
    )
    g_boltz = np.float32(hdr.evo_boltz_skip_max_scale) * _sigmoid_numpy(
        blis_linear_numpy(bg1, t["boltz_gate_fc2.weight"], t["boltz_gate_fc2.bias"], 3, hdr.evo_boltz_skip_hidden)
    )
    boltz_skip = (
        g_boltz[:, 0:1] * ((b4 - b4.mean(axis=-1, keepdims=True)) * act_b4)
        + g_boltz[:, 1:2] * ((b16 - b16.mean(axis=-1, keepdims=True)) * act_b16)
        + g_boltz[:, 2:3] * ((e_ind - e_ind.mean(axis=-1, keepdims=True)) * act_ind)
    )

    h_skip_raw = ctmc_skip + clade_skip + boltz_skip
    h_skip = (h_skip_raw - h_skip_raw.mean(axis=-1, keepdims=True)).astype(np.float32)
    h_i = (h_gnn + h_skip).astype(np.float32)

    # Low-rank r=8 local bilinear J_ij
    u_dc = t["j_u_dc"].astype(np.float32)  # [20, r]
    sym_r = (r * (r + 1)) // 2
    anti_r = (r * (r - 1)) // 2
    sym_idx_r, sym_idx_c = np.triu_indices(r, k=0)
    skew_idx_r, skew_idx_c = np.triu_indices(r, k=1)

    j_ij = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)
    row_i = np.arange(seq_len, dtype=np.int64)[:, None]
    rev_arr = np.asarray(rev_edge_slot, dtype=np.int64)
    is_canon = em & (rev_arr >= 0) & (row_i < safe_nbr)
    u_loc, kf_loc = np.nonzero(is_canon)
    if len(u_loc) > 0:
        v_loc = safe_nbr[u_loc, kf_loc]
        kr_loc = rev_arr[u_loc, kf_loc]
        e_fwd = e_out[u_loc, kf_loc]
        e_rev = e_out[v_loc, kr_loc]
        u_fwd = _gelu_exact_numpy(blis_linear_numpy(e_fwd, t["head_j1.weight"], t["head_j1.bias"], jh, d))
        u_rev = _gelu_exact_numpy(blis_linear_numpy(e_rev, t["head_j1.weight"], t["head_j1.bias"], jh, d))
        u_plus = np.float32(0.5) * (u_fwd + u_rev)
        c_sym = blis_linear_numpy(u_plus, t["head_c_sym.weight"], t["head_c_sym.bias"], sym_r, jh)
        c_p = np.zeros((len(u_loc), r, r), dtype=np.float32)
        c_p[:, sym_idx_r, sym_idx_c] = c_sym
        c_p[:, sym_idx_c, sym_idx_r] = c_sym
        if anti_r > 0:
            u_minus = np.float32(0.5) * (u_fwd - u_rev)
            c_anti = blis_linear_numpy(u_minus, t["head_c_anti.weight"], None, anti_r, jh)
            c_p[:, skew_idx_r, skew_idx_c] += c_anti
            c_p[:, skew_idx_c, skew_idx_r] -= c_anti
        c_p *= np.float32(s_j)
        j_p = np.einsum("ap,npq,bq->nab", u_dc, c_p, u_dc).astype(np.float32)  # [P, 20, 20]
        j_ij[u_loc, kf_loc] = j_p
        j_ij[v_loc, kr_loc] = j_p.transpose(0, 2, 1)

    # Optional Arm B GaussDCA analytical pairwise skip added directly into J_ij
    if (
        hdr.evo_use_gauss_dca_skip
        and gdca_u is not None
        and gdca_v is not None
        and gdca_k_fwd is not None
        and gdca_k_rev is not None
        and gdca_j is not None
        and len(gdca_u) > 0
    ):
        act_gdca = (has_col & (nf32[:, 229] > 0.5)).astype(np.float32)
        gg1 = _gelu_exact_numpy(
            blis_linear_numpy(
                gate_in,
                t["gauss_dca_gate_fc1.weight"],
                t["gauss_dca_gate_fc1.bias"],
                hdr.evo_gauss_dca_skip_hidden,
                PVVEP05_EVO_SKIP_GATE_IN_DIM,
            )
        )
        g_site = (
            np.float32(hdr.evo_gauss_dca_skip_max_scale)
            * _sigmoid_numpy(
                blis_linear_numpy(gg1, t["gauss_dca_gate_fc2.weight"], t["gauss_dca_gate_fc2.bias"], 1, hdr.evo_gauss_dca_skip_hidden)
            )[:, 0]
            * act_gdca
        )
        u_a = np.asarray(gdca_u, dtype=np.int64)
        v_a = np.asarray(gdca_v, dtype=np.int64)
        kf_a = np.asarray(gdca_k_fwd, dtype=np.int64)
        kr_a = np.asarray(gdca_k_rev, dtype=np.int64)
        g_pair = np.float32(0.5) * (g_site[u_a] + g_site[v_a]) * np.float32(s_j)
        j_add = np.asarray(gdca_j, dtype=np.float32) * g_pair[:, None, None]
        j_ij[u_a, kf_a] += j_add
        j_ij[v_a, kr_a] += j_add.transpose(0, 2, 1)

    # Global Rank-8 Hopfield / RBM mode
    w_raw = blis_linear_numpy(
        h_out, t["head_hopfield.weight"], t["head_hopfield.bias"], NUM_AA_CHANNELS * r_phy, d
    ).reshape(seq_len, NUM_AA_CHANNELS, r_phy)
    hop_w = (w_raw - w_raw.mean(axis=-2, keepdims=True)).astype(np.float32)
    gamma_eff = (t["hopfield_gamma"].astype(np.float32) * np.float32(s_j / math.sqrt(max(seq_len, 1)))).astype(
        np.float32
    )

    indel_hmm = blis_linear_numpy(
        h_out, t["head_indel_hmm.weight"], t["head_indel_hmm.bias"], NUM_INDEL_HMM_CHANNELS, d
    ).astype(np.float32)
    ins_aa = blis_linear_numpy(h_out, t["head_ins_aa.weight"], t["head_ins_aa.bias"], NUM_AA_CHANNELS, d).astype(
        np.float32
    )
    return h_i, j_ij, hop_w, gamma_eff, indel_hmm, ins_aa


def numpy_infer_pvvep05_struct3d(
    model: MmapPvvep05Model,
    *,
    base_node_feat: np.ndarray,
    coord_n_ca_c_o: np.ndarray,
    coord_mask: np.ndarray,
    torsion_pair_contig: np.ndarray,
    query_len: int,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    has_3d_edge: np.ndarray,
    rev_edge_slot: np.ndarray,
    same_chain: np.ndarray,
    raw_gnm_dynamics: np.ndarray | None = None,
    has_gnm_flag: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch `PVVEP05` `Struct3dTowerV3` (`80D`) inference (ensemble average).

    Accepts either pre-assembled 71D `base_node_feat` (with `[67..71)` GNM block) OR 67D
    `base_node_feat` + optional `raw_gnm_dynamics` (`[L_q, 3]`) which is appended via the
    exact pinned `encode_struct3d_v3_gnm_block_numpy` contract (`INV-V50-FORMAT-1`).
    """
    hdr = model.header
    if not hdr.has_struct3d:
        raise ValueError("PVVEP05 binary does not contain a Struct3dTowerV3 tower")
    bnf = np.asarray(base_node_feat, dtype=np.float32)
    if bnf.shape[-1] == 67:
        n_tot = int(bnf.shape[0])
        bnf_71 = np.zeros((n_tot, PVVEP05_STRUCT3D_BASE_NODE_DIM), dtype=np.float32)
        bnf_71[:, :67] = bnf
        q_cm = np.asarray(coord_mask[:query_len], dtype=np.bool_)
        bnf_71[:query_len, 67:71] = encode_struct3d_v3_gnm_block_numpy(
            raw_gnm_dynamics, q_cm, has_gnm_flag=has_gnm_flag
        )
        bnf = bnf_71
    elif bnf.shape[-1] != PVVEP05_STRUCT3D_BASE_NODE_DIM:
        raise ValueError(
            f"PVVEP05 Struct3dTowerV3 expects 67D or 71D base_node_feat, got shape {bnf.shape}"
        )
    torsions, edge_in = compute_struct3d_v2_geom_numpy(
        coord_n_ca_c_o=coord_n_ca_c_o,
        coord_mask=coord_mask,
        torsion_pair_contig=torsion_pair_contig,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        has_3d_edge=has_3d_edge,
        rev_edge_slot=rev_edge_slot,
        same_chain=same_chain,
        num_rbf=hdr.s3d_num_rbf,
        max_rel_pos=hdr.s3d_max_rel_pos,
        rbf_d_min=hdr.s3d_rbf_d_min,
        rbf_d_max=hdr.s3d_rbf_d_max,
    )
    node_in = np.concatenate([bnf, torsions], axis=-1).astype(np.float32)

    h_acc = None
    j_acc = None
    hmm_acc = None
    ins_acc = None
    for member in model.s3d_members:
        hm, jm, hmmm, insm = _infer_single_pvvep02_struct3d_member_numpy(
            member,
            hdr,  # type: ignore[arg-type]  # duck-typed identical s3d_* header fields
            node_in=node_in,
            edge_in=edge_in,
            query_len=query_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
        )
        if h_acc is None:
            h_acc = hm.astype(np.float64)
            j_acc = jm.astype(np.float64)
            hmm_acc = hmmm.astype(np.float64)
            ins_acc = insm.astype(np.float64)
        else:
            h_acc += hm
            j_acc += jm
            hmm_acc += hmmm
            ins_acc += insm
    inv_m = 1.0 / float(len(model.s3d_members))
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return (
        (h_acc * inv_m).astype(np.float32),
        (j_acc * inv_m).astype(np.float32),
        (hmm_acc * inv_m).astype(np.float32),
        (ins_acc * inv_m).astype(np.float32),
    )


def numpy_infer_pvvep05_evo(
    model: MmapPvvep05Model,
    *,
    node_feat: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    rev_edge_slot: np.ndarray,
    apc_mi_val: np.ndarray,
    gauss_dca_frob: np.ndarray,
    is_local_seq: np.ndarray,
    gdca_u: np.ndarray | None = None,
    gdca_v: np.ndarray | None = None,
    gdca_k_fwd: np.ndarray | None = None,
    gdca_k_rev: np.ndarray | None = None,
    gdca_j: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch `PVVEP05` `EvoTowerV4` inference -> `(h_i, J_ij, hop_w, hop_gamma_eff, indel_hmm, ins_aa)`."""
    hdr = model.header
    if not hdr.has_evo:
        raise ValueError("PVVEP05 binary does not contain an EvoTowerV4 tower")
    n_m = len(model.evo_members)
    if n_m == 1:
        return _infer_single_pvvep05_evo_member_numpy(
            model.evo_members[0],
            hdr,
            node_feat=node_feat,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gdca_u=gdca_u,
            gdca_v=gdca_v,
            gdca_k_fwd=gdca_k_fwd,
            gdca_k_rev=gdca_k_rev,
            gdca_j=gdca_j,
        )
    h_acc = None
    j_acc = None
    hmm_acc = None
    ins_acc = None
    hop_w_list: list[np.ndarray] = []
    hop_g_list: list[np.ndarray] = []
    inv_m = 1.0 / float(n_m)
    for member in model.evo_members:
        hm, jm, hw, hg, hmmm, insm = _infer_single_pvvep05_evo_member_numpy(
            member,
            hdr,
            node_feat=node_feat,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gdca_u=gdca_u,
            gdca_v=gdca_v,
            gdca_k_fwd=gdca_k_fwd,
            gdca_k_rev=gdca_k_rev,
            gdca_j=gdca_j,
        )
        if h_acc is None:
            h_acc = hm.astype(np.float64)
            j_acc = jm.astype(np.float64)
            hmm_acc = hmmm.astype(np.float64)
            ins_acc = insm.astype(np.float64)
        else:
            h_acc += hm
            j_acc += jm
            hmm_acc += hmmm
            ins_acc += insm
        hop_w_list.append(hw)
        hop_g_list.append((hg.astype(np.float64) * inv_m).astype(np.float32))
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return (
        (h_acc * inv_m).astype(np.float32),
        (j_acc * inv_m).astype(np.float32),
        np.concatenate(hop_w_list, axis=-1).astype(np.float32),
        np.concatenate(hop_g_list, axis=0).astype(np.float32),
        (hmm_acc * inv_m).astype(np.float32),
        (ins_acc * inv_m).astype(np.float32),
    )


def numpy_pvvep05_conditional_logits(
    h_i: np.ndarray,  # [L, 20]
    j_ij: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    wt_aa: np.ndarray,  # [L] int
    *,
    hopfield_w: np.ndarray | None = None,  # [L, 20, R]
    hopfield_gamma_eff: np.ndarray | None = None,  # [R]
) -> np.ndarray:
    """Pure-NumPy fp32 conditional logits `[L, 20]` including local Potts `J_ij` + Global Hopfield mode."""
    seq_len = int(h_i.shape[0])
    cond = np.array(h_i, dtype=np.float32, copy=True)
    if seq_len == 0:
        return cond
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    safe_nbr = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, seq_len - 1)
    nbr_aa = wt[safe_nbr]
    nbr_ok = em & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
    safe_aa = np.where(nbr_ok, nbr_aa, 0)
    ii, kk = np.meshgrid(np.arange(seq_len), np.arange(j_ij.shape[1]), indexing="ij")
    j_sel = j_ij[ii, kk, :, safe_aa]  # [L, K, 20]
    cond += (j_sel * nbr_ok[:, :, None].astype(np.float32)).sum(axis=1)

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w = np.asarray(hopfield_w, dtype=np.float32)  # [L, 20, R]
        g = np.asarray(hopfield_gamma_eff, dtype=np.float32)  # [R]
        valid = (wt >= 0) & (wt < NUM_AA_CHANNELS)
        safe_wt = np.where(valid, wt, 0)
        w_x = w[np.arange(seq_len), safe_wt, :] * valid[:, None].astype(np.float32)  # [L, R]
        s_tot = w_x.sum(axis=0, keepdims=True)  # [1, R]
        s_minus = (s_tot - w_x) * g[None, :]  # [L, R]
        cond += np.einsum("lar,lr->la", w, s_minus).astype(np.float32)
    return cond


def numpy_pvvep05_single_mutant_delta_e(
    h_i: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    wt_aa: np.ndarray,
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(cond_logits [L, 20], delta_e [L, 20])` in fp32 with exact `delta_e[i, wt_i] == 0.0`."""
    cond = numpy_pvvep05_conditional_logits(
        h_i, j_ij, nbr_idx, edge_mask, wt_aa, hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff
    )
    seq_len = int(h_i.shape[0])
    wt = np.asarray(wt_aa, dtype=np.int64)
    valid = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    safe_wt = np.where(valid, wt, 0)
    wt_val = cond[np.arange(seq_len), safe_wt][:, None]
    delta_e = np.where(valid[:, None], cond - wt_val, np.float32(0.0)).astype(np.float32)
    return cond, delta_e


def numpy_pvvep05_multi_mutant_delta_e(
    h_i: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    wt_aa: np.ndarray,
    mutations: list[tuple[int, int]],  # [(pos, alt_aa), ...]
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    cond_logits: np.ndarray | None = None,
) -> float:
    """Exact single-tower multi-mutant Potts + Global Hopfield ΔE in fp64 (`INV-V40-HOPFIELD-GAUGE-5`)."""
    wt = np.asarray(wt_aa, dtype=np.int64)
    seq_len = int(h_i.shape[0])
    dedup: dict[int, int] = {}
    for pos, alt in mutations:
        p = int(pos)
        a = int(alt)
        if 0 <= p < seq_len and 0 <= a < NUM_AA_CHANNELS and int(wt[p]) < NUM_AA_CHANNELS and a != int(wt[p]):
            dedup[p] = a
    if not dedup:
        return 0.0
    if cond_logits is None:
        cond_logits = numpy_pvvep05_conditional_logits(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff
        )
    # Sum of single-mutant conditional changes
    de = 0.0
    for p, a in dedup.items():
        de += float(cond_logits[p, a]) - float(cond_logits[p, int(wt[p])])

    # Local Potts pairwise epistasis for unordered pairs {u < v} in dedup
    mut_positions = sorted(dedup.keys())
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    for u in mut_positions:
        wu = int(wt[u])
        au = dedup[u]
        for k_s in range(nbr.shape[1]):
            if not em[u, k_s]:
                continue
            v = int(nbr[u, k_s])
            if v > u and v in dedup:
                wv = int(wt[v])
                av = dedup[v]
                j_mat = j_ij[u, k_s]
                de += (
                    float(j_mat[au, av])
                    - float(j_mat[au, wv])
                    - float(j_mat[wu, av])
                    + float(j_mat[wu, wv])
                )

    # Exact Global Hopfield pairwise epistasis O(|M| * R):
    # 0.5 * sum_m gamma_m * [(sum_{p in M} dW_p)^2 - sum_{p in M} dW_p^2]
    if hopfield_w is not None and hopfield_gamma_eff is not None and len(mut_positions) >= 2:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        dw_sum = np.zeros_like(g64)
        dw_sq_sum = np.zeros_like(g64)
        for p in mut_positions:
            dw = w64[p, dedup[p], :] - w64[p, int(wt[p]), :]
            dw_sum += dw
            dw_sq_sum += dw * dw
        de += 0.5 * float(np.sum(g64 * (dw_sum * dw_sum - dw_sq_sum)))
    return float(de)


def numpy_pvvep05_row_centered_rms(
    mat: np.ndarray,  # [L, 20]
    *,
    site_weights: np.ndarray | None = None,
    eps: float = PVVEP05_DEFAULT_RMS_EPS,
    min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> tuple[float, bool]:
    """Canonical row-centered weighted RMS (`INV-V50-FUSION-3`).

    Returns `(sigma, has_nonzero_var)` where `z_c(i, a) = x(i, a) - mean_b x(i, b)` and
    `sigma = max(sqrt(weighted_mean(z_c^2) + eps), min_scale)`.
    """
    c64 = np.asarray(mat, dtype=np.float64)
    if c64.shape[0] == 0:
        return float(min_scale), False
    row_fin = np.all(np.isfinite(c64), axis=-1)
    if not np.any(row_fin):
        return float(min_scale), False
    safe_c = np.where(row_fin[:, None], c64, 0.0)
    z_c = safe_c - safe_c.mean(axis=-1, keepdims=True)
    sq_site = np.where(row_fin, (z_c * z_c).mean(axis=-1), 0.0)
    if site_weights is not None:
        raw_sw = np.asarray(site_weights, dtype=np.float64)
        sw = np.where(row_fin & np.isfinite(raw_sw), np.maximum(raw_sw, 0.0), 0.0)
        sw_sum = float(sw.sum())
        if sw_sum > 0.0:
            mean_sq = float((sq_site * sw).sum() / sw_sum)
        else:
            mean_sq = float(sq_site[row_fin].mean())
    else:
        mean_sq = float(sq_site[row_fin].mean())
    sigma = max(math.sqrt(mean_sq + float(eps)), float(min_scale))
    has_var = (mean_sq > 0.0) and (sigma > float(min_scale))
    return float(sigma), bool(has_var)


def numpy_pvvep05_tower_rms_scale(
    cond_logits: np.ndarray,  # [L, 20]
    *,
    site_weights: np.ndarray | None = None,
    eps: float = PVVEP05_DEFAULT_RMS_EPS,
    min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Computes canonical WT-free row-centered weighted RMS scale `sigma` (`INV-V50-FUSION-3`)."""
    sigma, _ = numpy_pvvep05_row_centered_rms(
        cond_logits, site_weights=site_weights, eps=eps, min_scale=min_scale
    )
    return sigma


def compute_pvvep05_afdb_packing_c3d_numpy(
    ca_coords: np.ndarray | None,  # [L, 3] float32 or None
    coord_mask: np.ndarray,  # [L] bool
    *,
    modality: int,
    plddt: np.ndarray | None = None,  # [L] float32 in [0, 100]
    fusion_afdb_pack_k: float = PVVEP05_DEFAULT_FUSION_AFDB_PACK_K,
) -> np.ndarray:
    """Computes `PVVEP05` per-residue `c_3d` with Targeted Fix A AF2 non-local Cα packing gate (`INV-V50-FUSION-3`).

    - Experimental: `c_3d[i] = 1.0` when `coord_mask[i]` and finite `Cα[i]`, else `0.0`.
    - AlphaFold: `c_3d[i] = clamp(plddt[i]/100, 0, 1) * pack_factor(i)` where
      `pack_factor(i) = 1.0` if `k_pack <= 0.0`, else `n_nl(i) / (n_nl(i) + k_pack)` with
      `n_nl(i) = |{j : |i-j| >= 6, valid[j], ||Cα[i] - Cα[j]||_2 <= 10.0 Å}|` (zero `0/0` NaN!).
    """
    cm = np.asarray(coord_mask, dtype=np.bool_)
    seq_len = int(cm.shape[0])
    if seq_len == 0:
        return np.zeros((0,), dtype=np.float32)
    if ca_coords is not None:
        ca = np.asarray(ca_coords, dtype=np.float64)
        valid = cm & np.all(np.isfinite(ca), axis=-1)
    else:
        ca = None
        valid = cm.copy()
    if int(modality) == int(StructureModality.EXPERIMENTAL):
        return valid.astype(np.float32)
    if int(modality) != int(StructureModality.ALPHAFOLD):
        return np.zeros((seq_len,), dtype=np.float32)

    if plddt is None:
        base_c = valid.astype(np.float64)
    else:
        p = np.asarray(plddt, dtype=np.float64)
        p_clean = np.where(np.isfinite(p), np.clip(p / 100.0, 0.0, 1.0), 0.0)
        base_c = np.where(valid, p_clean, 0.0)

    k_pack = float(fusion_afdb_pack_k)
    if (not math.isfinite(k_pack)) or k_pack <= 0.0 or ca is None:
        return np.where(valid, base_c, 0.0).astype(np.float32)

    idx = np.arange(seq_len, dtype=np.int64)
    non_local = np.abs(idx[:, None] - idx[None, :]) >= 6
    ca_safe = np.where(valid[:, None], ca, 0.0)
    diff = ca_safe[:, None, :] - ca_safe[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    pair_ok = valid[:, None] & valid[None, :] & non_local & (d2 <= 100.0)
    n_nl = pair_ok.sum(axis=-1).astype(np.float64)
    pack_factor = n_nl / (n_nl + k_pack)
    return np.where(valid, base_c * pack_factor, 0.0).astype(np.float32)


def _numpy_pvvep05_fuse_3d_pillar_with_scale(
    de_3d: np.ndarray,  # [L, 20] neural 3D ΔE
    *,
    c_3d: np.ndarray,  # [L] float32
    coord_mask: np.ndarray,  # [L] bool
    phys_ddg: np.ndarray | None = None,  # [L, 20] float32/float16 analytical Phys ΔΔG
    fusion_phys_ddg_alpha: float = PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA,
    rms_eps: float = PVVEP05_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
    sigma_3d: float | None = None,
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Unified 3D Pillar (`s_3d`) + canonical per-site neural attenuation slab (`INV-W1-POTTS-STATE-1`).

    Returns `(s_3d [L, 20] fp32, sigma_3d, sigma_phys, sigma_u3d, pillar_3d_nn_scale [L] fp32)`.
    """
    de32 = np.asarray(de_3d, dtype=np.float64)
    seq_len = int(de32.shape[0])
    c32 = np.asarray(c_3d, dtype=np.float64)
    cm = np.asarray(coord_mask, dtype=np.bool_)
    unit_scale = np.ones((seq_len,), dtype=np.float32)

    if sigma_3d is None:
        sig3d, _ = numpy_pvvep05_row_centered_rms(de32, site_weights=c32, eps=rms_eps, min_scale=rms_min_scale)
    else:
        sig3d = max(float(sigma_3d), float(rms_min_scale))
    s_3d_nn = de32 / sig3d

    alpha = float(fusion_phys_ddg_alpha)
    if (not math.isfinite(alpha)) or alpha <= 0.0 or phys_ddg is None or seq_len == 0:
        return s_3d_nn.astype(np.float32), sig3d, 0.0, 1.0, unit_scale
    alpha = min(max(alpha, 0.0), 1.0)

    p64_raw = np.asarray(phys_ddg, dtype=np.float64)
    p64 = np.where(np.isfinite(p64_raw), p64_raw, 0.0)
    site_ok = cm & np.any(p64 != 0.0, axis=-1)
    if not np.any(site_ok):
        return s_3d_nn.astype(np.float32), sig3d, 0.0, 1.0, unit_scale

    w_phys = c32 * site_ok.astype(np.float64)
    if float(w_phys.sum()) <= 0.0:
        w_phys = site_ok.astype(np.float64)
    sig_phys, has_phys_var = numpy_pvvep05_row_centered_rms(
        p64, site_weights=w_phys, eps=rms_eps, min_scale=rms_min_scale
    )
    if not has_phys_var:
        return s_3d_nn.astype(np.float32), sig3d, sig_phys, 1.0, unit_scale

    a_site = np.where(site_ok, alpha, 0.0)[:, None]
    p_safe = np.where(site_ok[:, None], p64 / sig_phys, 0.0)
    u_3d = (1.0 - a_site) * s_3d_nn + a_site * p_safe
    sig_u3d, has_u3d_var = numpy_pvvep05_row_centered_rms(
        u_3d, site_weights=c32, eps=rms_eps, min_scale=rms_min_scale
    )
    if not has_u3d_var:
        return s_3d_nn.astype(np.float32), sig3d, sig_phys, sig_u3d, unit_scale
    inv_u3d = 1.0 / max(float(sig_u3d), float(rms_min_scale))
    nn_scale = (1.0 - a_site[:, 0]) * inv_u3d
    nn_scale_f32 = np.where(np.isfinite(nn_scale) & (nn_scale > 0.0), nn_scale, 0.0).astype(np.float32)
    return (u_3d * inv_u3d).astype(np.float32), sig3d, sig_phys, sig_u3d, nn_scale_f32


def numpy_pvvep05_fuse_3d_pillar(
    de_3d: np.ndarray,  # [L, 20] neural 3D ΔE
    *,
    c_3d: np.ndarray,  # [L] float32
    coord_mask: np.ndarray,  # [L] bool
    phys_ddg: np.ndarray | None = None,  # [L, 20] float32/float16 analytical Phys ΔΔG
    fusion_phys_ddg_alpha: float = PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA,
    rms_eps: float = PVVEP05_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
    sigma_3d: float | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Unified 3D Pillar (`s_3d`) with per-site abstention guards (`INV-V50-FUSION-3`).

    Returns `(s_3d [L, 20] fp32, sigma_3d, sigma_phys, sigma_u3d)`.
    Guarantees continuous `alpha -> 0+` limit and zero neural attenuation on abstaining sites.
    """
    s_3d, sig3d, sig_phys, sig_u3d, _ = _numpy_pvvep05_fuse_3d_pillar_with_scale(
        de_3d,
        c_3d=c_3d,
        coord_mask=coord_mask,
        phys_ddg=phys_ddg,
        fusion_phys_ddg_alpha=fusion_phys_ddg_alpha,
        rms_eps=rms_eps,
        rms_min_scale=rms_min_scale,
        sigma_3d=sigma_3d,
    )
    return s_3d, sig3d, sig_phys, sig_u3d


def _numpy_pvvep05_fuse_msa_pillar_with_scale(
    de_evo: np.ndarray,  # [L, 20] neural Evo ΔE
    *,
    has_msa_col: np.ndarray,  # [L] bool
    neff: float,
    gap_frac: np.ndarray | None = None,  # [L] float32 in [0, 1]
    prod_gemme_delta_e: np.ndarray | None = None,  # [L, 20] analytical GEMME ΔE
    fusion_gemme_alpha_max: float = PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX,
    fusion_gemme_neff_mid: float = PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID,
    fusion_gemme_gap_power: float = PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
    rms_eps: float = PVVEP05_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
    sigma_evo: float | None = None,
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Unified MSA Pillar (`s_msa`) + canonical per-site neural attenuation slab (`INV-W1-POTTS-STATE-1`).

    Returns `(s_msa [L, 20] fp32, sigma_evo, sigma_gemme, sigma_umsa, pillar_evo_nn_scale [L] fp32)`.
    """
    de64 = np.asarray(de_evo, dtype=np.float64)
    seq_len = int(de64.shape[0])
    hmc = np.asarray(has_msa_col, dtype=np.bool_)
    w_msa = hmc.astype(np.float64)
    unit_scale = np.ones((seq_len,), dtype=np.float32)

    if sigma_evo is None:
        sig_evo, _ = numpy_pvvep05_row_centered_rms(de64, site_weights=w_msa, eps=rms_eps, min_scale=rms_min_scale)
    else:
        sig_evo = max(float(sigma_evo), float(rms_min_scale))
    s_evo = de64 / sig_evo

    alpha_max = float(fusion_gemme_alpha_max)
    neff_val = float(neff) if (math.isfinite(float(neff)) and float(neff) > 0.0) else 0.0
    if (
        (not math.isfinite(alpha_max))
        or alpha_max <= 0.0
        or prod_gemme_delta_e is None
        or seq_len == 0
        or neff_val <= 0.0
    ):
        return s_evo.astype(np.float32), sig_evo, 0.0, 1.0, unit_scale
    alpha_max = min(max(alpha_max, 0.0), 1.0)

    g64_raw = np.asarray(prod_gemme_delta_e, dtype=np.float64)
    g64 = np.where(np.isfinite(g64_raw), g64_raw, 0.0)
    site_ok = hmc & np.any(g64 != 0.0, axis=-1)
    if not np.any(site_ok):
        return s_evo.astype(np.float32), sig_evo, 0.0, 1.0, unit_scale

    sig_gemme, has_gemme_var = numpy_pvvep05_row_centered_rms(
        g64, site_weights=site_ok.astype(np.float64), eps=rms_eps, min_scale=rms_min_scale
    )
    if not has_gemme_var:
        return s_evo.astype(np.float32), sig_evo, sig_gemme, 1.0, unit_scale

    neff_mid = max(float(fusion_gemme_neff_mid), 1.0e-12)
    neff_gate = neff_val / (neff_val + neff_mid)
    p_gap = float(fusion_gemme_gap_power)
    if gap_frac is None or (not math.isfinite(p_gap)) or p_gap <= 0.0:
        gap_factor = np.ones((seq_len,), dtype=np.float64)
    else:
        gf = np.asarray(gap_frac, dtype=np.float64)
        g_clamped = np.where(np.isfinite(gf), np.clip(gf, 0.0, 1.0), 0.0)
        gap_factor = np.power(1.0 - g_clamped, p_gap)

    a_site = np.where(site_ok, np.clip(alpha_max * neff_gate * gap_factor, 0.0, 1.0), 0.0)[:, None]
    g_safe = np.where(site_ok[:, None], g64 / sig_gemme, 0.0)
    u_msa = (1.0 - a_site) * s_evo + a_site * g_safe
    sig_umsa, has_umsa_var = numpy_pvvep05_row_centered_rms(
        u_msa, site_weights=w_msa, eps=rms_eps, min_scale=rms_min_scale
    )
    if not has_umsa_var:
        return s_evo.astype(np.float32), sig_evo, sig_gemme, sig_umsa, unit_scale
    inv_umsa = 1.0 / max(float(sig_umsa), float(rms_min_scale))
    nn_scale = (1.0 - a_site[:, 0]) * inv_umsa
    nn_scale_f32 = np.where(np.isfinite(nn_scale) & (nn_scale > 0.0), nn_scale, 0.0).astype(np.float32)
    return (u_msa * inv_umsa).astype(np.float32), sig_evo, sig_gemme, sig_umsa, nn_scale_f32


def numpy_pvvep05_fuse_msa_pillar(
    de_evo: np.ndarray,  # [L, 20] neural Evo ΔE
    *,
    has_msa_col: np.ndarray,  # [L] bool
    neff: float,
    gap_frac: np.ndarray | None = None,  # [L] float32 in [0, 1]
    prod_gemme_delta_e: np.ndarray | None = None,  # [L, 20] analytical GEMME ΔE
    fusion_gemme_alpha_max: float = PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX,
    fusion_gemme_neff_mid: float = PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID,
    fusion_gemme_gap_power: float = PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
    rms_eps: float = PVVEP05_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
    sigma_evo: float | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Unified MSA Pillar (`s_msa`) with per-site abstention & depth/gap gating (`INV-V50-FUSION-3`).

    Returns `(s_msa [L, 20] fp32, sigma_evo, sigma_gemme, sigma_umsa)`.
    """
    s_msa, sig_evo, sig_gemme, sig_umsa, _ = _numpy_pvvep05_fuse_msa_pillar_with_scale(
        de_evo,
        has_msa_col=has_msa_col,
        neff=neff,
        gap_frac=gap_frac,
        prod_gemme_delta_e=prod_gemme_delta_e,
        fusion_gemme_alpha_max=fusion_gemme_alpha_max,
        fusion_gemme_neff_mid=fusion_gemme_neff_mid,
        fusion_gemme_gap_power=fusion_gemme_gap_power,
        rms_eps=rms_eps,
        rms_min_scale=rms_min_scale,
        sigma_evo=sigma_evo,
    )
    return s_msa, sig_evo, sig_gemme, sig_umsa


def compute_pvvep05_fusion_weights_numpy(
    *,
    c_3d: np.ndarray,  # [L] float32
    shell_cons: np.ndarray,  # [L] float32 in [0, 1]
    has_msa_col: np.ndarray,  # [L] bool
    has_msa: bool,
    neff: float,
    fusion_weight: float = PVVEP05_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = PVVEP05_DEFAULT_NEFF_RAMP_K,
    fusion_cons_lambda: float = PVVEP05_DEFAULT_FUSION_CONS_LAMBDA,
    fusion_msa_ic_floor: float = PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes `PVVEP05` orthogonal 3D vs. MSA weights `(alpha_3d, beta_evo)` with Targeted Fix B & IDR dual-zero guard (`INV-V50-FUSION-3`)."""
    c = np.clip(np.nan_to_num(np.asarray(c_3d, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    seq_len = int(c.shape[0])
    if seq_len == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    hmc = np.asarray(has_msa_col, dtype=np.bool_)
    sc = np.clip(np.nan_to_num(np.asarray(shell_cons, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    valid_cnt = int(np.sum(hmc))
    mean_shell_cons = float(sc[hmc].mean()) if (has_msa and valid_cnt > 0) else 0.0
    ic_floor = min(max(float(fusion_msa_ic_floor), 0.0), 1.0)
    ic_factor = min(max(max(mean_shell_cons, ic_floor), 0.0), 1.0)

    neff_val = float(neff) if (math.isfinite(float(neff)) and float(neff) > 0.0) else 0.0
    g_p = (neff_val / (neff_val + max(float(neff_ramp_k), 1.0e-12))) if (has_msa and neff_val > 0.0) else 0.0
    fw = float(fusion_weight) if (math.isfinite(float(fusion_weight)) and float(fusion_weight) > 0.0) else 0.0
    w_eff = fw * g_p * ic_factor

    if w_eff <= 0.0:
        c_out = c if float(c.sum()) > 0.0 else np.ones((seq_len,), dtype=np.float64)
        return c_out.astype(np.float32), np.zeros((seq_len,), dtype=np.float32)

    denom = 1.0 + w_eff
    alpha_3d = c / denom
    lam = min(max(float(fusion_cons_lambda), 0.0), 1.0)
    beta_base = w_eff / denom
    b_arr = beta_base * (lam * sc + (1.0 - lam))
    # Dual-zero guard: on an AF2 IDR (`c_3d[i] == 0.0`) with an MSA column, guarantee `beta_evo[i] > 0.0`!
    dual_zero = bool(has_msa) & (c == 0.0) & hmc & (b_arr <= 0.0)
    beta_evo = np.where(dual_zero, beta_base * 1.0e-3, b_arr)
    return alpha_3d.astype(np.float32), beta_evo.astype(np.float32)


def numpy_pvvep05_fuse_towers(
    *,
    de_3d: np.ndarray | None,
    de_evo: np.ndarray | None,
    c_3d: np.ndarray | None = None,
    coord_mask: np.ndarray | None = None,
    phys_ddg: np.ndarray | None = None,
    shell_cons: np.ndarray | None = None,
    has_msa_col: np.ndarray | None = None,
    gap_frac: np.ndarray | None = None,
    prod_gemme_delta_e: np.ndarray | None = None,
    neff: float = 0.0,
    fusion_weight: float = PVVEP05_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = PVVEP05_DEFAULT_NEFF_RAMP_K,
    rms_eps: float = PVVEP05_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
    fusion_cons_lambda: float = PVVEP05_DEFAULT_FUSION_CONS_LAMBDA,
    fusion_gemme_alpha_max: float = PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX,
    fusion_gemme_neff_mid: float = PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID,
    fusion_gemme_gap_power: float = PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
    fusion_phys_ddg_alpha: float = PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA,
    fusion_msa_ic_floor: float = PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR,
    sigma_3d: float | None = None,
    sigma_evo: float | None = None,
) -> dict[str, Any]:
    """Complete Pure-NumPy reference mirror of `PVVEP05` Hierarchical 3-Pillar Fusion (`INV-V50-FUSION-3`)."""
    if de_3d is None and de_evo is None:
        raise ValueError("numpy_pvvep05_fuse_towers requires at least one of de_3d or de_evo")
    seq_len = int(de_3d.shape[0]) if de_3d is not None else int(de_evo.shape[0])  # type: ignore[union-attr]

    c3d_arr = np.ones((seq_len,), dtype=np.float32) if c_3d is None else np.asarray(c_3d, dtype=np.float32)
    cm_arr = np.ones((seq_len,), dtype=np.bool_) if coord_mask is None else np.asarray(coord_mask, dtype=np.bool_)
    hmc_arr = (
        np.ones((seq_len,), dtype=np.bool_) if has_msa_col is None else np.asarray(has_msa_col, dtype=np.bool_)
    )
    sc_arr = (
        np.zeros((seq_len,), dtype=np.float32) if shell_cons is None else np.asarray(shell_cons, dtype=np.float32)
    )

    s_3d: np.ndarray | None = None
    sig3d_out: float | None = None
    sig_phys_out = 0.0
    sig_u3d_out = 1.0
    pillar_3d_nn_scale = np.zeros((seq_len,), dtype=np.float32)
    if de_3d is not None:
        s_3d, sig3d_out, sig_phys_out, sig_u3d_out, pillar_3d_nn_scale = _numpy_pvvep05_fuse_3d_pillar_with_scale(
            de_3d,
            c_3d=c3d_arr,
            coord_mask=cm_arr,
            phys_ddg=phys_ddg,
            fusion_phys_ddg_alpha=fusion_phys_ddg_alpha,
            rms_eps=rms_eps,
            rms_min_scale=rms_min_scale,
            sigma_3d=sigma_3d,
        )

    s_msa: np.ndarray | None = None
    sigevo_out: float | None = None
    sig_gemme_out = 0.0
    sig_umsa_out = 1.0
    pillar_evo_nn_scale = np.zeros((seq_len,), dtype=np.float32)
    if de_evo is not None:
        s_msa, sigevo_out, sig_gemme_out, sig_umsa_out, pillar_evo_nn_scale = _numpy_pvvep05_fuse_msa_pillar_with_scale(
            de_evo,
            has_msa_col=hmc_arr,
            neff=neff,
            gap_frac=gap_frac,
            prod_gemme_delta_e=prod_gemme_delta_e,
            fusion_gemme_alpha_max=fusion_gemme_alpha_max,
            fusion_gemme_neff_mid=fusion_gemme_neff_mid,
            fusion_gemme_gap_power=fusion_gemme_gap_power,
            rms_eps=rms_eps,
            rms_min_scale=rms_min_scale,
            sigma_evo=sigma_evo,
        )

    if s_3d is not None and s_msa is None:
        alpha_3d = np.ones((seq_len,), dtype=np.float32)
        beta_evo = np.zeros((seq_len,), dtype=np.float32)
        fused_single_de = s_3d.copy()
    elif s_3d is None and s_msa is not None:
        alpha_3d = np.zeros((seq_len,), dtype=np.float32)
        beta_evo = np.ones((seq_len,), dtype=np.float32)
        fused_single_de = s_msa.copy()
    else:
        assert s_3d is not None and s_msa is not None
        alpha_3d, beta_evo = compute_pvvep05_fusion_weights_numpy(
            c_3d=c3d_arr,
            shell_cons=sc_arr,
            has_msa_col=hmc_arr,
            has_msa=(neff > 0.0 and bool(np.any(hmc_arr))),
            neff=neff,
            fusion_weight=fusion_weight,
            neff_ramp_k=neff_ramp_k,
            fusion_cons_lambda=fusion_cons_lambda,
            fusion_msa_ic_floor=fusion_msa_ic_floor,
        )
        fused_single_de = (alpha_3d[:, None] * s_3d + beta_evo[:, None] * s_msa).astype(np.float32)

    return {
        "fused_single_de": fused_single_de,
        "alpha_3d": alpha_3d,
        "beta_evo": beta_evo,
        "pillar_3d_nn_scale": pillar_3d_nn_scale,
        "pillar_evo_nn_scale": pillar_evo_nn_scale,
        "s_3d": s_3d,
        "s_msa": s_msa,
        "sigma_3d": sig3d_out,
        "sigma_evo": sigevo_out,
        "sigma_phys": sig_phys_out,
        "sigma_u3d": sig_u3d_out,
        "sigma_gemme": sig_gemme_out,
        "sigma_umsa": sig_umsa_out,
    }


def _numpy_pvvep05_tower_multi_epistasis(
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    sigma: float,
    rms_min_scale: float,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    dedup: list[tuple[int, int]],
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Exact un-diluted multi-mutant local Potts `J_ij` + `O(|M|*R)` Hopfield epistasis matching Rust `tower_multi_mutant_epistasis_f64`."""
    total = _numpy_tower_multi_epistasis(
        j_ij, nbr_idx, edge_mask, sigma, rms_min_scale, site_weights, wt_aa, dedup
    )
    if hopfield_w is not None and hopfield_gamma_eff is not None and len(dedup) >= 2:
        inv_sig = 1.0 / float(max(float(sigma), float(rms_min_scale)))
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        dw_sum = np.zeros_like(g64)
        w_dw_sum = np.zeros_like(g64)
        w_dw_sq_sum = np.zeros_like(g64)
        for pos, alt in dedup:
            wt_u = int(wt_aa[pos])
            if 0 <= wt_u < NUM_AA_CHANNELS and 0 <= alt < NUM_AA_CHANNELS:
                w_p = float(site_weights[pos])
                dw = w64[pos, alt, :] - w64[pos, wt_u, :]
                dw_sum += dw
                w_dw_sum += w_p * dw
                w_dw_sq_sum += w_p * dw * dw
        total += 0.5 * float(np.sum(g64 * (w_dw_sum * dw_sum - w_dw_sq_sum))) * inv_sig
    return float(total)


def numpy_fuse_pvvep05_multi_mutant(
    *,
    fused_single_de: np.ndarray,  # [L, 20]
    wt_aa: np.ndarray,  # [L] int
    mutations: list[tuple[int, int]],
    alpha_3d: np.ndarray,  # [L]
    beta_evo: np.ndarray,  # [L]
    s3d_potts: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None,  # (J_ij, nbr_idx, edge_mask, sigma_3d)
    evo_potts: tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None, np.ndarray | None] | None = None,
    pillar_3d_nn_scale: np.ndarray | None = None,
    pillar_evo_nn_scale: np.ndarray | None = None,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact `PVVEP05` fused multi-mutant scorer (`fused_single_de` + consistently attenuated Potts `J_ij` & Hopfield cross-terms, `INV-V50-FUSION-3`, `INV-W1-POTTS-STATE-1`)."""
    if not mutations:
        return 0.0
    wt = np.asarray(wt_aa, dtype=np.int64)
    seq_len = int(len(wt))
    dedup_map: dict[int, int] = {}
    for pos, alt in mutations:
        p, a = int(pos), int(alt)
        if 0 <= p < seq_len and 0 <= a < NUM_AA_CHANNELS and 0 <= int(wt[p]) < NUM_AA_CHANNELS and a != int(wt[p]):
            dedup_map[p] = a
    dedup = list(dedup_map.items())
    if not dedup:
        return 0.0
    total = sum(float(fused_single_de[p, a]) for p, a in dedup)
    if len(dedup) == 1:
        return float(total)
    if s3d_potts is not None:
        j3, nbr3, em3, sig3 = s3d_potts
        a3_arr = np.asarray(alpha_3d, dtype=np.float64)
        active_3d = [(p, a) for p, a in dedup if float(a3_arr[p]) > 0.0]
        if len(active_3d) >= 2:
            if pillar_3d_nn_scale is not None:
                p3 = np.asarray(pillar_3d_nn_scale, dtype=np.float64)
                p3_clean = np.where(np.isfinite(p3) & (p3 > 0.0), p3, 0.0)
            else:
                p3_clean = np.ones((seq_len,), dtype=np.float64)
            eff_3d = np.where(np.isfinite(a3_arr) & (a3_arr > 0.0), a3_arr, 0.0) * p3_clean
            total += _numpy_pvvep05_tower_multi_epistasis(
                j3, nbr3, em3, sig3, rms_min_scale, eff_3d, wt, active_3d
            )
    if evo_potts is not None:
        je, nbre, eme, sige, hop_w, hop_g = evo_potts
        be_arr = np.asarray(beta_evo, dtype=np.float64)
        active_evo = [(p, a) for p, a in dedup if float(be_arr[p]) > 0.0]
        if len(active_evo) >= 2:
            if pillar_evo_nn_scale is not None:
                pe = np.asarray(pillar_evo_nn_scale, dtype=np.float64)
                pe_clean = np.where(np.isfinite(pe) & (pe > 0.0), pe, 0.0)
            else:
                pe_clean = np.ones((seq_len,), dtype=np.float64)
            eff_evo = np.where(np.isfinite(be_arr) & (be_arr > 0.0), be_arr, 0.0) * pe_clean
            total += _numpy_pvvep05_tower_multi_epistasis(
                je,
                nbre,
                eme,
                sige,
                rms_min_scale,
                eff_evo,
                wt,
                active_evo,
                hopfield_w=hop_w,
                hopfield_gamma_eff=hop_g,
            )
    return float(total)


def _log_sigmoid_f64(x: float) -> float:
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def _log_softmax_20_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return np.full(NUM_AA_CHANNELS, -math.log(float(NUM_AA_CHANNELS)), dtype=np.float64)
    m = float(np.max(x))
    return x - (m + math.log(float(np.sum(np.exp(x - m)))))


def _score_pvvep04_tower_deletion_span(
    h_i: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    indel_hmm_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    sigma: float,
    del_s: int,
    del_e: int,
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """S2 exact weighted deletion span score with D->M close & exact O(|D|*R) Hopfield span removal."""
    seq_len = int(h_i.shape[0])
    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))
    del_hmm_ll = 0.0
    potts_e_sum = 0.0
    internal_j_sum = 0.0
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)

    for i in range(del_s, del_e):
        w_i = float(site_weights[i])
        if w_i != 0.0:
            hmm_logit = float(indel_hmm_logits[i, 0 if i == del_s else 1])
            del_hmm_ll += w_i * _log_sigmoid_f64(hmm_logit)
        wi = int(wt[i])
        if wi < 0 or wi >= NUM_AA_CHANNELS:
            continue
        potts_e_sum += w_i * float(h_i[i, wi])
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if j < 0 or j >= seq_len:
                continue
            wj = int(wt[j])
            if wj < 0 or wj >= NUM_AA_CHANNELS:
                continue
            j_val = float(j_ij[i, s, wi, wj])
            if del_s <= j < del_e:
                w_ij = 0.5 * (w_i + float(site_weights[j]))
                potts_e_sum += w_ij * j_val
                internal_j_sum += w_ij * j_val
            else:
                potts_e_sum += w_i * j_val

    # Exact D->M close term when deletion ends before C-terminus
    if del_e < seq_len:
        w_e = float(site_weights[del_e])
        if w_e != 0.0:
            del_hmm_ll += w_e * _log_sigmoid_f64(-float(indel_hmm_logits[del_e, 1]))

    # Exact O(|D|*R) weighted Global Hopfield span removal (`INV-V40-HOPFIELD-GAUGE-5`)
    hop_rem = 0.0
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        valid_all = (wt >= 0) & (wt < NUM_AA_CHANNELS)
        safe_all = np.where(valid_all, wt, 0)
        wx_all = w64[np.arange(seq_len), safe_all, :] * valid_all[:, None].astype(np.float64)  # [L, R]
        s_m = wx_all.sum(axis=0)  # [R]
        d_slice = wx_all[del_s:del_e]  # [|D|, R]
        sw_d = np.asarray(site_weights[del_s:del_e], dtype=np.float64)[:, None]  # [|D|, 1]
        d_m = d_slice.sum(axis=0)
        wd_m = (sw_d * d_slice).sum(axis=0)
        qw_m = (sw_d * d_slice * d_slice).sum(axis=0)
        hop_rem = float(np.sum(g64 * (wd_m * s_m - 0.5 * wd_m * d_m - 0.5 * qw_m)))

    return float(del_hmm_ll - (potts_e_sum - 0.5 * internal_j_sum + hop_rem) * inv_sigma)


def _score_pvvep04_tower_insertion_span(
    cond_logits: np.ndarray,
    indel_hmm_logits: np.ndarray,
    ins_aa_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    sigma: float,
    prefix: int,
    ins_aa: np.ndarray,
    *,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """S2 insertion span score with exact zero-sum centered insertion log-odds & junction WT energy."""
    seq_len = int(cond_logits.shape[0])
    ins_len = int(len(ins_aa))
    if seq_len == 0 or ins_len == 0:
        return 0.0
    left = min(max(prefix - 1, 0), seq_len - 1)
    right = min(prefix, seq_len - 1)
    w_junc = 0.5 * (float(site_weights[left]) + float(site_weights[right]))
    if w_junc == 0.0:
        return 0.0

    logit_mi = float(indel_hmm_logits[left, 2])
    logit_ii = float(indel_hmm_logits[left, 3])
    trans_ll = (
        _log_sigmoid_f64(logit_mi)
        + float(ins_len - 1) * _log_sigmoid_f64(logit_ii)
        + _log_sigmoid_f64(-logit_ii)
    )
    log_probs = _log_softmax_20_f64(ins_aa_logits[left])
    mean_lp = float(np.mean(log_probs))
    emit_ll = 0.0
    for a_raw in ins_aa:
        a = int(a_raw)
        if 0 <= a < NUM_AA_CHANNELS:
            emit_ll += float(log_probs[a]) - mean_lp

    wt = np.asarray(wt_aa, dtype=np.int64)
    e_left = float(cond_logits[left, int(wt[left])]) if 0 <= int(wt[left]) < NUM_AA_CHANNELS else 0.0
    e_right = (
        e_left
        if right == left
        else (float(cond_logits[right, int(wt[right])]) if 0 <= int(wt[right]) < NUM_AA_CHANNELS else 0.0)
    )
    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))
    e_junc_norm = 0.5 * (e_left + e_right) * inv_sigma
    return float(w_junc * (trans_ll + emit_ll - e_junc_norm))


def score_pvvep05_indel_edit_numpy(
    *,
    wt_aa: np.ndarray,  # [L] int
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,  # [M] int
    h_i: np.ndarray,  # [L, 20]
    j_ij: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    indel_hmm_logits: np.ndarray,  # [L, 4]
    ins_aa_logits: np.ndarray,  # [L, 20]
    sigma: float,
    site_weights: np.ndarray | None = None,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    indel_reg_beta: float = PVVEP05_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = PVVEP05_DEFAULT_INDEL_REG_HALF_WIN,
    register_sub_de: np.ndarray | None = None,  # optional pre-weighted fused_single_de [L, 20]
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """S2 exact thermodynamic single-tower indel scorer (`INV-V40-INDEL-S2-6` / `INV-V50-FUSION-3`).

    Guarantees:
    - Exact `0.0` for WT no-op edits.
    - Equal-length edits sum exact per-site `_reg_sub_cost` + midpoint-weighted Potts/Hopfield epistasis matching Rust `score_pvvep05_multi_mutant`.
    - Bounded 7-pt Boltzmann register log-mean-exp (`min S(δ) <= S_S2 <= max S(δ)`) for pure deletions & insertions.
    - Includes `D->M` close, zero-sum centered insertion log-odds, and exact weighted Hopfield span removal.
    - When `register_sub_de` is supplied (e.g. `fused_single_de`), equal-length and register-shift substitution costs use it directly.
    """
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))

    if del_len == ins_len and (del_len == 0 or np.array_equal(wt[ds0:de0], ins)):
        return 0.0

    sw = np.ones(seq_len, dtype=np.float64) if site_weights is None else np.asarray(site_weights, dtype=np.float64)
    cond, de_mat = numpy_pvvep05_single_mutant_delta_e(
        h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff
    )
    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))

    def _reg_sub_cost(pos: int, alt_aa: int) -> float:
        if register_sub_de is not None:
            return float(register_sub_de[pos, alt_aa])
        return float(sw[pos]) * float(de_mat[pos, alt_aa]) * inv_sigma

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS
            and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS
            and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        total = sum(_reg_sub_cost(p, alt) for p, alt in muts)
        if len(muts) >= 2:
            total += _numpy_pvvep05_tower_multi_epistasis(
                j_ij,
                nbr_idx,
                edge_mask,
                sigma,
                rms_min_scale,
                sw,
                wt,
                muts,
                hopfield_w=hopfield_w,
                hopfield_gamma_eff=hopfield_gamma_eff,
            )
        return float(total)

    def _eval_del(ds: int, de: int) -> float:
        return _score_pvvep04_tower_deletion_span(
            h_i,
            j_ij,
            nbr_idx,
            edge_mask,
            indel_hmm_logits,
            sw,
            wt,
            sigma,
            ds,
            de,
            hopfield_w=hopfield_w,
            hopfield_gamma_eff=hopfield_gamma_eff,
            rms_min_scale=rms_min_scale,
        )

    def _eval_ins(pref: int, ins_slice: np.ndarray) -> float:
        return _score_pvvep04_tower_insertion_span(
            cond,
            indel_hmm_logits,
            ins_aa_logits,
            sw,
            wt,
            sigma,
            pref,
            ins_slice,
            rms_min_scale=rms_min_scale,
        )

    radius = max(int(indel_reg_half_win), 0)
    beta = float(indel_reg_beta)
    if radius <= 0 or (del_len > 0 and ins_len > 0):
        sc = 0.0
        if del_len > 0:
            sc += _eval_del(ds0, de0)
        if ins_len > 0:
            sc += _eval_ins(ds0, ins)
        return float(sc)

    cand_scores: list[float] = []
    if del_len > 0 and ins_len == 0:
        for delta in range(-radius, radius + 1):
            ds = ds0 + delta
            de = de0 + delta
            if ds < 0 or de > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos = ds0 + t
                    alt_aa = int(wt[de0 + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += _reg_sub_cost(pos, alt_aa)
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos = de0 - k_sh + t
                    alt_aa = int(wt[ds0 - k_sh + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += _reg_sub_cost(pos, alt_aa)
            cand_scores.append(_eval_del(ds, de) + sub_cost)
    elif ins_len > 0 and del_len == 0:
        mut_seq = np.concatenate([wt[:ds0], ins, wt[de0:]], axis=0)
        for delta in range(-radius, radius + 1):
            p = ds0 + delta
            if p < 0 or p > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos = ds0 + t
                    alt_aa = int(mut_seq[ds0 + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += _reg_sub_cost(pos, alt_aa)
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos = ds0 - k_sh + t
                    alt_aa = int(mut_seq[ds0 - k_sh + ins_len + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += _reg_sub_cost(pos, alt_aa)
            ins_slice = mut_seq[p : p + ins_len]
            cand_scores.append(_eval_ins(p, ins_slice) + sub_cost)

    if not cand_scores:
        return 0.0
    arr = np.asarray(cand_scores, dtype=np.float64)
    scaled = beta * arr
    m_max = float(np.max(scaled))
    # Log-mean-exp guarantees strict boundedness: min(arr) <= S_S2 <= max(arr)
    return float((m_max + math.log(float(np.mean(np.exp(scaled - m_max))))) / beta)


_LOG_UNIF_20_F64: float = -math.log(float(NUM_AA_CHANNELS))


def _clamped_sigmoid_f64(logit: float, eps: float = PVVEP05_UNIFIED_MDI_PROB_EPS) -> float:
    x = float(logit)
    if not math.isfinite(x):
        p = 0.5
    elif x >= 0.0:
        p = 1.0 / (1.0 + math.exp(-x))
    else:
        ex = math.exp(x)
        p = ex / (1.0 + ex)
    return min(max(p, float(eps)), 1.0 - float(eps))


def _potts_wt_margin_f64(cond_row: np.ndarray, wt_i: int, inv_sigma: float) -> float:
    """Unsaturated zero-sum Potts WT margin `(cond[wt_i] - mean_20(cond)) / sigma_T` in fp64 `nats`."""
    if wt_i < 0 or wt_i >= NUM_AA_CHANNELS:
        return 0.0
    row = np.asarray(cond_row, dtype=np.float64)
    if not np.all(np.isfinite(row)):
        return 0.0
    return float((float(row[wt_i]) - float(np.mean(row))) * inv_sigma)


def _eval_boltzmann_register_shift_lme_f64(
    *,
    wt: np.ndarray,
    ds0: int,
    de0: int,
    ins: np.ndarray,
    eval_del: Any,
    eval_ins: Any,
    sub_cost_fn: Any,
    indel_reg_beta: float,
    indel_reg_half_win: int,
) -> float:
    """Exact Boltzmann register-shift log-mean-exp marginalization for pure deletions & pure insertions."""
    seq_len = int(len(wt))
    del_len = de0 - ds0
    ins_len = int(len(ins))
    radius = max(int(indel_reg_half_win), 0)
    beta = float(indel_reg_beta)
    if radius <= 0 or (del_len > 0 and ins_len > 0):
        sc = 0.0
        if del_len > 0:
            sc += float(eval_del(ds0, de0))
        if ins_len > 0:
            sc += float(eval_ins(ds0, ins))
        return float(sc)

    cand_scores: list[float] = []
    if del_len > 0 and ins_len == 0:
        for delta in range(-radius, radius + 1):
            ds = ds0 + delta
            de = de0 + delta
            if ds < 0 or de > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos = ds0 + t
                    alt_aa = int(wt[de0 + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(sub_cost_fn(pos, alt_aa))
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos = de0 - k_sh + t
                    alt_aa = int(wt[ds0 - k_sh + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(sub_cost_fn(pos, alt_aa))
            cand_scores.append(float(eval_del(ds, de)) + sub_cost)
    elif ins_len > 0 and del_len == 0:
        mut_seq = np.concatenate([wt[:ds0], ins, wt[de0:]], axis=0)
        for delta in range(-radius, radius + 1):
            p = ds0 + delta
            if p < 0 or p > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos = ds0 + t
                    alt_aa = int(mut_seq[ds0 + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(sub_cost_fn(pos, alt_aa))
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos = ds0 - k_sh + t
                    alt_aa = int(mut_seq[ds0 - k_sh + ins_len + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(sub_cost_fn(pos, alt_aa))
            ins_slice = mut_seq[p : p + ins_len]
            cand_scores.append(float(eval_ins(p, ins_slice)) + sub_cost)

    if not cand_scores:
        return 0.0
    arr = np.asarray(cand_scores, dtype=np.float64)
    scaled = beta * arr
    m_max = float(np.max(scaled))
    return float((m_max + math.log(float(np.mean(np.exp(scaled - m_max))))) / beta)


def _score_pvvep05_tower_deletion_span_unified_mdi(
    cond_logits: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    indel_hmm_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    sigma: float,
    del_s: int,
    del_e: int,
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact `UnifiedMdi` single-tower deletion log-odds in fp64 (`INV-V60-UNIFIED-SCALE-1`)."""
    seq_len = int(cond_logits.shape[0])
    ds = max(min(int(del_s), seq_len), 0)
    de = max(min(int(del_e), seq_len), ds)
    if seq_len == 0 or ds >= de:
        return 0.0

    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    sw = np.asarray(site_weights, dtype=np.float64)

    delta_trans = 0.0
    delta_emit = 0.0
    internal_j_sum = 0.0

    for i in range(ds, de):
        w_i = float(sw[i])
        if w_i != 0.0:
            p_md_i = _clamped_sigmoid_f64(float(indel_hmm_logits[i, 0]))
            p_mm_i = 1.0 - p_md_i
            if i == ds:
                delta_trans += w_i * (math.log(p_md_i) - math.log(p_mm_i))
            else:
                p_dd_i = _clamped_sigmoid_f64(float(indel_hmm_logits[i, 1]))
                delta_trans += w_i * (math.log(p_dd_i) - math.log(p_mm_i))

        wi = int(wt[i])
        if wi < 0 or wi >= NUM_AA_CHANNELS:
            continue
        if w_i != 0.0:
            delta_emit -= w_i * _potts_wt_margin_f64(cond_logits[i], wi, inv_sigma)
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if ds <= j < de and j != i:
                wj = int(wt[j])
                if 0 <= wj < NUM_AA_CHANNELS:
                    w_ij = 0.5 * (w_i + float(sw[j]))
                    if w_ij != 0.0:
                        internal_j_sum += w_ij * float(j_ij[i, s, wi, wj])

    # Trailing D->M close vs M->M when deletion ends strictly before C-terminus (e < L)
    if de < seq_len:
        w_e = float(sw[de])
        if w_e != 0.0:
            p_md_e = _clamped_sigmoid_f64(float(indel_hmm_logits[de, 0]))
            p_mm_e = 1.0 - p_md_e
            p_dd_e = _clamped_sigmoid_f64(float(indel_hmm_logits[de, 1]))
            p_dm_e = 1.0 - p_dd_e
            delta_trans += w_e * (math.log(p_dm_e) - math.log(p_mm_e))

    # Exact Hopfield internal-span double-counting removal (`-hop_internal = +0.5 * sum_m gamma_m * (wd_m * d_m - qw_m)`)
    hop_internal = 0.0
    if hopfield_w is not None and hopfield_gamma_eff is not None and (de - ds) >= 2:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        wt_d = wt[ds:de]
        valid_d = (wt_d >= 0) & (wt_d < NUM_AA_CHANNELS)
        safe_d = np.where(valid_d, wt_d, 0)
        d_slice = w64[np.arange(ds, de), safe_d, :] * valid_d[:, None].astype(np.float64)
        sw_d = sw[ds:de, None]
        d_m = d_slice.sum(axis=0)
        wd_m = (sw_d * d_slice).sum(axis=0)
        qw_m = (sw_d * d_slice * d_slice).sum(axis=0)
        hop_internal = -0.5 * float(np.sum(g64 * (wd_m * d_m - qw_m)))

    delta_emit += (0.5 * internal_j_sum - hop_internal) * inv_sigma
    return float(delta_trans + delta_emit)


def _score_pvvep05_tower_insertion_span_unified_mdi(
    cond_logits: np.ndarray,
    indel_hmm_logits: np.ndarray,
    ins_aa_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    sigma: float,
    prefix: int,
    ins_aa: np.ndarray,
    *,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact `UnifiedMdi` single-tower insertion log-odds in fp64 (`INV-V60-UNIFIED-SCALE-1`)."""
    seq_len = int(cond_logits.shape[0])
    ins = np.asarray(ins_aa, dtype=np.int64)
    ins_len = int(len(ins))
    if seq_len == 0 or ins_len == 0:
        return 0.0
    left = min(max(int(prefix) - 1, 0), seq_len - 1)
    right = min(max(int(prefix), 0), seq_len - 1)
    sw = np.asarray(site_weights, dtype=np.float64)
    w_junc = 0.5 * (float(sw[left]) + float(sw[right]))
    if w_junc == 0.0:
        return 0.0

    p_md_l = _clamped_sigmoid_f64(float(indel_hmm_logits[left, 0]))
    p_mm_l = 1.0 - p_md_l
    p_mi_l = _clamped_sigmoid_f64(float(indel_hmm_logits[left, 2]))
    p_ii_l = _clamped_sigmoid_f64(float(indel_hmm_logits[left, 3]))
    trans_ll = (
        math.log(p_mi_l)
        + float(ins_len - 1) * math.log(p_ii_l)
        + math.log(1.0 - p_ii_l)
        - math.log(p_mm_l)
    )

    log_probs = _log_softmax_20_f64(ins_aa_logits[left])
    mean_lp = float(np.mean(log_probs))
    emit_ll = 0.0
    for a_raw in ins:
        a = int(a_raw)
        if 0 <= a < NUM_AA_CHANNELS:
            emit_ll += float(log_probs[a]) - mean_lp

    wt = np.asarray(wt_aa, dtype=np.int64)
    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))
    c_left = _potts_wt_margin_f64(cond_logits[left], int(wt[left]), inv_sigma)
    c_right = c_left if right == left else _potts_wt_margin_f64(cond_logits[right], int(wt[right]), inv_sigma)
    c_junc = 0.5 * (c_left + c_right)
    return float(w_junc * (trans_ll + emit_ll - c_junc))


def score_pvvep05_indel_edit_unified_mdi_numpy(
    *,
    wt_aa: np.ndarray,  # [L] int
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,  # [M] int
    h_i: np.ndarray,  # [L, 20]
    j_ij: np.ndarray,  # [L, K, 20, 20]
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    indel_hmm_logits: np.ndarray,  # [L, 4]
    ins_aa_logits: np.ndarray,  # [L, 20]
    sigma: float,
    site_weights: np.ndarray | None = None,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    register_sub_de: np.ndarray | None = None,  # optional pre-weighted fused_single_de [L, 20]
    cond_logits: np.ndarray | None = None,  # optional precomputed cond_logits [L, 20]
    indel_reg_beta: float = PVVEP05_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = 0,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact single-tower `UnifiedMdi` edit scorer in fp64 (`INV-V60-UNIFIED-SCALE-1`).

    Dispatches:
    - WT no-op -> `0.0`
    - Equal-length replacement (`del_len == ins_len`) -> Potts multi-mutant scorer in unified `nats`
    - Pure deletion -> `_score_pvvep05_tower_deletion_span_unified_mdi`
    - Pure insertion -> `_score_pvvep05_tower_insertion_span_unified_mdi`
    - Mixed `delins` (`del_len != ins_len`, both `> 0`) -> exact deletion + insertion sum in `nats`.
    """
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))

    if del_len == ins_len and (del_len == 0 or np.array_equal(wt[ds0:de0], ins)):
        return 0.0

    sw = np.ones(seq_len, dtype=np.float64) if site_weights is None else np.asarray(site_weights, dtype=np.float64)
    if cond_logits is None:
        cond, de_mat = numpy_pvvep05_single_mutant_delta_e(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff
        )
    else:
        cond = np.asarray(cond_logits, dtype=np.float32)
        valid_wt = (wt >= 0) & (wt < NUM_AA_CHANNELS)
        safe_wt = np.where(valid_wt, wt, 0)
        wt_val = cond[np.arange(seq_len), safe_wt][:, None]
        de_mat = np.where(valid_wt[:, None], cond - wt_val, np.float32(0.0)).astype(np.float32)

    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS
            and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS
            and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        if register_sub_de is not None:
            total = sum(float(register_sub_de[p, alt]) for p, alt in muts)
        else:
            total = sum(float(sw[p]) * float(de_mat[p, alt]) * inv_sigma for p, alt in muts)
        if len(muts) >= 2:
            total += _numpy_pvvep05_tower_multi_epistasis(
                j_ij,
                nbr_idx,
                edge_mask,
                sigma,
                rms_min_scale,
                sw,
                wt,
                muts,
                hopfield_w=hopfield_w,
                hopfield_gamma_eff=hopfield_gamma_eff,
            )
        return float(total)

    def _sub_cost(pos: int, alt_aa: int) -> float:
        if register_sub_de is not None:
            return float(register_sub_de[pos, alt_aa])
        return float(sw[pos]) * float(de_mat[pos, alt_aa]) * inv_sigma

    def _eval_del(ds: int, de: int) -> float:
        return _score_pvvep05_tower_deletion_span_unified_mdi(
            cond,
            j_ij,
            nbr_idx,
            edge_mask,
            indel_hmm_logits,
            sw,
            wt,
            sigma,
            ds,
            de,
            hopfield_w=hopfield_w,
            hopfield_gamma_eff=hopfield_gamma_eff,
            rms_min_scale=rms_min_scale,
        )

    def _eval_ins(pref: int, ins_slice: np.ndarray) -> float:
        return _score_pvvep05_tower_insertion_span_unified_mdi(
            cond,
            indel_hmm_logits,
            ins_aa_logits,
            sw,
            wt,
            sigma,
            pref,
            ins_slice,
            rms_min_scale=rms_min_scale,
        )

    return _eval_boltzmann_register_shift_lme_f64(
        wt=wt,
        ds0=ds0,
        de0=de0,
        ins=ins,
        eval_del=_eval_del,
        eval_ins=_eval_ins,
        sub_cost_fn=_sub_cost,
        indel_reg_beta=indel_reg_beta,
        indel_reg_half_win=indel_reg_half_win,
    )


def score_pvvep05_fused_indel_edit_unified_mdi_numpy(
    *,
    wt_aa: np.ndarray,  # [L] int
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,  # [M] int
    fused_single_de: np.ndarray,  # [L, 20]
    alpha_3d: np.ndarray,  # [L]
    beta_evo: np.ndarray,  # [L]
    s3d_tower: dict[str, Any] | None = None,
    evo_tower: dict[str, Any] | None = None,
    pillar_3d_nn_scale: np.ndarray | None = None,
    pillar_evo_nn_scale: np.ndarray | None = None,
    indel_reg_beta: float = PVVEP05_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = PVVEP05_DEFAULT_INDEL_REG_HALF_WIN,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact fused multi-tower (`3D+MSA`, `3D-only`, `MSA-only`) `UnifiedMdi` scorer in fp64 (`INV-V60-UNIFIED-SCALE-1`).

    Applies Boltzmann register-shift marginalization (`delta in [-half_win..+half_win]` with `fused_single_de`
    shift cost) for pure deletions & pure insertions when `indel_reg_half_win > 0`; mixed `delins` stays unshifted.
    """
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))

    if del_len == ins_len and (del_len == 0 or np.array_equal(wt[ds0:de0], ins)):
        return 0.0

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS
            and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS
            and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        s3d_potts = (
            (s3d_tower["j_ij"], s3d_tower["nbr_idx"], s3d_tower["edge_mask"], float(s3d_tower["sigma"]))
            if s3d_tower is not None
            else None
        )
        evo_potts = (
            (
                evo_tower["j_ij"],
                evo_tower["nbr_idx"],
                evo_tower["edge_mask"],
                float(evo_tower["sigma"]),
                evo_tower.get("hopfield_w"),
                evo_tower.get("hopfield_gamma_eff"),
            )
            if evo_tower is not None
            else None
        )
        p3d_scale = (
            pillar_3d_nn_scale
            if pillar_3d_nn_scale is not None
            else (s3d_tower.get("pillar_nn_scale") if s3d_tower is not None else None)
        )
        pevo_scale = (
            pillar_evo_nn_scale
            if pillar_evo_nn_scale is not None
            else (evo_tower.get("pillar_nn_scale") if evo_tower is not None else None)
        )
        return numpy_fuse_pvvep05_multi_mutant(
            fused_single_de=fused_single_de,
            wt_aa=wt,
            mutations=muts,
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_potts=s3d_potts,
            evo_potts=evo_potts,
            pillar_3d_nn_scale=p3d_scale,
            pillar_evo_nn_scale=pevo_scale,
            rms_min_scale=rms_min_scale,
        )

    active_towers: list[tuple[dict[str, Any], np.ndarray]] = []
    if s3d_tower is not None:
        active_towers.append((s3d_tower, np.asarray(alpha_3d, dtype=np.float64)))
    if evo_tower is not None:
        active_towers.append((evo_tower, np.asarray(beta_evo, dtype=np.float64)))
    if not active_towers:
        return 0.0

    def _eval_del(ds: int, de: int) -> float:
        sc = 0.0
        for tower, sw in active_towers:
            sc += _score_pvvep05_tower_deletion_span_unified_mdi(
                tower["cond_logits"],
                tower["j_ij"],
                tower["nbr_idx"],
                tower["edge_mask"],
                tower["indel_hmm_logits"],
                sw,
                wt,
                float(tower["sigma"]),
                ds,
                de,
                hopfield_w=tower.get("hopfield_w"),
                hopfield_gamma_eff=tower.get("hopfield_gamma_eff"),
                rms_min_scale=rms_min_scale,
            )
        return float(sc)

    def _eval_ins(pref: int, ins_slice: np.ndarray) -> float:
        sc = 0.0
        for tower, sw in active_towers:
            sc += _score_pvvep05_tower_insertion_span_unified_mdi(
                tower["cond_logits"],
                tower["indel_hmm_logits"],
                tower["ins_aa_logits"],
                sw,
                wt,
                float(tower["sigma"]),
                pref,
                ins_slice,
                rms_min_scale=rms_min_scale,
            )
        return float(sc)

    return _eval_boltzmann_register_shift_lme_f64(
        wt=wt,
        ds0=ds0,
        de0=de0,
        ins=ins,
        eval_del=_eval_del,
        eval_ins=_eval_ins,
        sub_cost_fn=lambda pos, alt_aa: float(fused_single_de[pos, alt_aa]),
        indel_reg_beta=indel_reg_beta,
        indel_reg_half_win=indel_reg_half_win,
    )


def score_pvvep05_fused_indel_edit_s2_numpy(
    *,
    wt_aa: np.ndarray,  # [L] int
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,  # [M] int
    fused_single_de: np.ndarray,  # [L, 20]
    alpha_3d: np.ndarray,  # [L]
    beta_evo: np.ndarray,  # [L]
    s3d_tower: dict[str, Any] | None = None,
    evo_tower: dict[str, Any] | None = None,
    pillar_3d_nn_scale: np.ndarray | None = None,
    pillar_evo_nn_scale: np.ndarray | None = None,
    indel_reg_beta: float = PVVEP05_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = PVVEP05_DEFAULT_INDEL_REG_HALF_WIN,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact fused dual-tower (`3D+MSA`, `3D-only`, `MSA-only`) legacy `S2` scorer mirroring Rust `kernel_v2.rs`.

    Avoids double-counting `fused_single_de` on equal-length replacements and register shifts, and sums
    active towers inside each Boltzmann shift `delta` prior to a single log-mean-exp marginalization.
    """
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))

    if del_len == ins_len and (del_len == 0 or np.array_equal(wt[ds0:de0], ins)):
        return 0.0

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS
            and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS
            and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        s3d_potts = (
            (s3d_tower["j_ij"], s3d_tower["nbr_idx"], s3d_tower["edge_mask"], float(s3d_tower["sigma"]))
            if s3d_tower is not None
            else None
        )
        evo_potts = (
            (
                evo_tower["j_ij"],
                evo_tower["nbr_idx"],
                evo_tower["edge_mask"],
                float(evo_tower["sigma"]),
                evo_tower.get("hopfield_w"),
                evo_tower.get("hopfield_gamma_eff"),
            )
            if evo_tower is not None
            else None
        )
        p3d_scale = (
            pillar_3d_nn_scale
            if pillar_3d_nn_scale is not None
            else (s3d_tower.get("pillar_nn_scale") if s3d_tower is not None else None)
        )
        pevo_scale = (
            pillar_evo_nn_scale
            if pillar_evo_nn_scale is not None
            else (evo_tower.get("pillar_nn_scale") if evo_tower is not None else None)
        )
        return numpy_fuse_pvvep05_multi_mutant(
            fused_single_de=fused_single_de,
            wt_aa=wt,
            mutations=muts,
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_potts=s3d_potts,
            evo_potts=evo_potts,
            pillar_3d_nn_scale=p3d_scale,
            pillar_evo_nn_scale=pevo_scale,
            rms_min_scale=rms_min_scale,
        )

    active_towers: list[tuple[dict[str, Any], np.ndarray]] = []
    if s3d_tower is not None:
        active_towers.append((s3d_tower, np.asarray(alpha_3d, dtype=np.float64)))
    if evo_tower is not None:
        active_towers.append((evo_tower, np.asarray(beta_evo, dtype=np.float64)))
    if not active_towers:
        return 0.0

    def _eval_del(ds: int, de: int) -> float:
        sc = 0.0
        for tower, sw in active_towers:
            sc += _score_pvvep04_tower_deletion_span(
                tower["h_i"],
                tower["j_ij"],
                tower["nbr_idx"],
                tower["edge_mask"],
                tower["indel_hmm_logits"],
                sw,
                wt,
                float(tower["sigma"]),
                ds,
                de,
                hopfield_w=tower.get("hopfield_w"),
                hopfield_gamma_eff=tower.get("hopfield_gamma_eff"),
                rms_min_scale=rms_min_scale,
            )
        return float(sc)

    def _eval_ins(pref: int, ins_slice: np.ndarray) -> float:
        sc = 0.0
        for tower, sw in active_towers:
            sc += _score_pvvep04_tower_insertion_span(
                tower["cond_logits"],
                tower["indel_hmm_logits"],
                tower["ins_aa_logits"],
                sw,
                wt,
                float(tower["sigma"]),
                pref,
                ins_slice,
                rms_min_scale=rms_min_scale,
            )
        return float(sc)

    radius = max(int(indel_reg_half_win), 0)
    beta = float(indel_reg_beta)
    if radius <= 0 or (del_len > 0 and ins_len > 0):
        sc = 0.0
        if del_len > 0:
            sc += _eval_del(ds0, de0)
        if ins_len > 0:
            sc += _eval_ins(ds0, ins)
        return float(sc)

    cand_scores: list[float] = []
    if del_len > 0 and ins_len == 0:
        for delta in range(-radius, radius + 1):
            ds = ds0 + delta
            de = de0 + delta
            if ds < 0 or de > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos = ds0 + t
                    alt_aa = int(wt[de0 + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(fused_single_de[pos, alt_aa])
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos = de0 - k_sh + t
                    alt_aa = int(wt[ds0 - k_sh + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(fused_single_de[pos, alt_aa])
            cand_scores.append(_eval_del(ds, de) + sub_cost)
    elif ins_len > 0 and del_len == 0:
        mut_seq = np.concatenate([wt[:ds0], ins, wt[de0:]], axis=0)
        for delta in range(-radius, radius + 1):
            p = ds0 + delta
            if p < 0 or p > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos = ds0 + t
                    alt_aa = int(mut_seq[ds0 + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(fused_single_de[pos, alt_aa])
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos = ds0 - k_sh + t
                    alt_aa = int(mut_seq[ds0 - k_sh + ins_len + t])
                    if 0 <= alt_aa < NUM_AA_CHANNELS and int(wt[pos]) != alt_aa:
                        sub_cost += float(fused_single_de[pos, alt_aa])
            ins_slice = mut_seq[p : p + ins_len]
            cand_scores.append(_eval_ins(p, ins_slice) + sub_cost)

    if not cand_scores:
        return 0.0
    arr = np.asarray(cand_scores, dtype=np.float64)
    scaled = beta * arr
    m_max = float(np.max(scaled))
    return float((m_max + math.log(float(np.mean(np.exp(scaled - m_max))))) / beta)


def _build_synthetic_pvvep05_evo_sample(evo_cfg_dict: dict[str, Any]) -> Any:
    """Deterministic small synthetic `EvoV4SampleRecord` for fail-closed PyTorch<->NumPy parity."""
    from .model_v2 import EvoV4SampleRecord

    rng = np.random.Generator(np.random.PCG64(20260404))
    seq_len = 24
    k = int(evo_cfg_dict["k_neighbors"])
    nf = np.zeros((seq_len, PVVEP05_EVO_NODE_IN_DIM), dtype=np.float32)
    # 5-shell Hellinger sqrt(p)
    probs = rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=(seq_len, NUM_PHYLO_SHELLS_V4)).astype(np.float32)
    nf[:, :100] = np.sqrt(probs).reshape(seq_len, 100)
    nf[:, 100:105] = 1.0
    nf[:, 105:110] = np.array([0.4, 0.5, 0.7, 0.9, 1.0], dtype=np.float32)
    nf[:, 110] = 1.15  # N_eff ~= 992
    nf[:, 111:115] = np.array([0.75, 0.4, 0.05, 0.9], dtype=np.float32)
    nf[:, 115:117] = 1.0
    from .constants import compute_evo_v4_cross_shell_jsd_dh_numpy

    jsd4, dh4 = compute_evo_v4_cross_shell_jsd_dh_numpy(probs, np.ones((seq_len, NUM_PHYLO_SHELLS_V4), dtype=np.bool_))
    nf[:, 117:121] = jsd4
    nf[:, 121:125] = dh4
    nf[:, 125:129] = rng.normal(0.0, 0.5, size=(seq_len, 4)).astype(np.float32)
    nf[:, 129:149] = rng.uniform(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 149:169] = rng.uniform(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 169:189] = rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 189:209] = rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 209:229] = rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 229] = 1.0
    nf[:, 230:232] = np.array([0.8, 0.5], dtype=np.float32)
    pos = np.arange(seq_len, dtype=np.float32)
    nf[:, 232] = np.exp(-pos / 10.0)
    nf[:, 233] = np.exp(-pos / 40.0)
    nf[:, 234] = np.exp(-(seq_len - 1 - pos) / 10.0)
    nf[:, 235] = np.exp(-(seq_len - 1 - pos) / 40.0)
    nf[:, 236] = pos / max(seq_len - 1, 1)
    nf[:, 237] = math.log1p(seq_len) / 8.0

    nbr_idx = np.zeros((seq_len, k), dtype=np.int32)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    rev_slot = np.full((seq_len, k), -1, dtype=np.int16)
    apc_mi = np.zeros((seq_len, k), dtype=np.float32)
    gdca_frob = np.zeros((seq_len, k), dtype=np.float32)
    is_local = np.zeros((seq_len, k), dtype=np.float32)
    slot_maps: list[dict[int, int]] = []
    for i in range(seq_len):
        nbrs = [j for j in range(seq_len) if j != i][:k]
        sm: dict[int, int] = {}
        for ks, j in enumerate(nbrs):
            nbr_idx[i, ks] = j
            edge_mask[i, ks] = True
            if abs(j - i) <= 6:
                is_local[i, ks] = 1.0
            else:
                apc_mi[i, ks] = 0.25
                gdca_frob[i, ks] = 0.40
            sm[j] = ks
        slot_maps.append(sm)
    for i in range(seq_len):
        for ks in range(k):
            if edge_mask[i, ks]:
                j = int(nbr_idx[i, ks])
                rev_slot[i, ks] = np.int16(slot_maps[j].get(i, -1))

    if bool(evo_cfg_dict.get("use_gauss_dca_skip", False)):
        u_l, v_l, kf_l, kr_l, j_l = [], [], [], [], []
        for i in range(0, seq_len - 7, 3):
            j = i + 7
            kf = slot_maps[i].get(j, -1)
            kr = slot_maps[j].get(i, -1)
            if kf >= 0 and kr >= 0:
                u_l.append(i)
                v_l.append(j)
                kf_l.append(kf)
                kr_l.append(kr)
                jm = rng.normal(0.0, 0.2, size=(20, 20)).astype(np.float32)
                jm -= jm.mean(axis=-1, keepdims=True)
                jm -= jm.mean(axis=-2, keepdims=True)
                j_l.append(jm)
        gdca_u = np.asarray(u_l, dtype=np.int32)
        gdca_v = np.asarray(v_l, dtype=np.int32)
        gdca_kf = np.asarray(kf_l, dtype=np.int16)
        gdca_kr = np.asarray(kr_l, dtype=np.int16)
        gdca_j = np.stack(j_l, axis=0) if j_l else np.zeros((0, 20, 20), dtype=np.float32)
    else:
        gdca_u = np.zeros((0,), dtype=np.int32)
        gdca_v = np.zeros((0,), dtype=np.int32)
        gdca_kf = np.zeros((0,), dtype=np.int16)
        gdca_kr = np.zeros((0,), dtype=np.int16)
        gdca_j = np.zeros((0, 20, 20), dtype=np.float32)

    aa = rng.integers(0, 20, size=seq_len, dtype=np.uint8)
    return EvoV4SampleRecord(
        accession="SYN_PVVEP04_EVO",
        stratum=0,
        aux_flags=0,
        has_msa=True,
        n_eff_full=992.0,
        seq_len=seq_len,
        node_feat=nf,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        rev_edge_slot=rev_slot,
        apc_mi_val=apc_mi,
        gauss_dca_frob=gdca_frob,
        is_local_seq=is_local,
        gdca_u=gdca_u,
        gdca_v=gdca_v,
        gdca_k_fwd=gdca_kf,
        gdca_k_rev=gdca_kr,
        gdca_j=gdca_j,
        aa_u8=aa,
        homolog_aa_u8=np.full((8, seq_len), 20, dtype=np.uint8),
        homolog_valid=np.zeros((8,), dtype=np.bool_),
        deep_aa_target=np.zeros((seq_len, 20), dtype=np.float32),
        deep_msa_valid=np.zeros(seq_len, dtype=np.bool_),
        deep_t_jet=np.zeros(seq_len, dtype=np.float32),
        indel_hmm_trans=np.zeros((seq_len, 4), dtype=np.float32),
        indel_hmm_valid=np.zeros(seq_len, dtype=np.uint8),
        indel_ins_aa_u8=np.zeros((seq_len, 20), dtype=np.uint8),
        aux_site_flags=np.zeros(seq_len, dtype=np.uint16),
        msa_col_masked=np.zeros(seq_len, dtype=np.bool_),
        is_superres_tier=False,
        is_masked_view=False,
        aux_cont=np.zeros((seq_len, 4), dtype=np.float32),
        pvtopo_target=np.zeros((seq_len, 13), dtype=np.float32),
        phylo_kingdom_rate=np.zeros((seq_len, 2), dtype=np.float32),
        burial_hse_target=np.zeros((seq_len, 2), dtype=np.float32),
        dssp_ss_target=np.zeros(seq_len, dtype=np.uint8),
        coord_mask_3d=np.zeros(seq_len, dtype=np.bool_),
        gnm_dynamics_target=np.zeros((seq_len, 3), dtype=np.float32),
        phys_ddg_target=np.zeros((seq_len, 20), dtype=np.float32),
    )


def _verify_pvvep05_pytorch_vs_numpy_parity(
    *,
    mmap_model: MmapPvvep05Model,
    s3d_ref_cfg: dict[str, Any] | None,
    s3d_state_dicts: list[dict[str, np.ndarray]],
    s3d_samples: list[Any],
    evo_ref_cfg: dict[str, Any] | None,
    evo_state_dicts: list[dict[str, np.ndarray]],
    evo_samples: list[Any],
    parity_tol: float,
    drop_hopfield: bool = False,
) -> dict[str, Any]:
    import torch
    from .model_v2 import (
        EvoTowerV4,
        EvoTowerV4Config,
        Struct3dTowerV2,
        Struct3dTowerV2Config,
        collate_evo_v4_batch,
        collate_struct3d_v2_batch,
    )

    report: dict[str, Any] = {"parity_tol": float(parity_tol)}
    if s3d_ref_cfg is not None and s3d_samples:
        cfg_s = Struct3dTowerV2Config.from_dict(s3d_ref_cfg)
        models_s: list[Struct3dTowerV2] = []
        for sd in s3d_state_dicts:
            m = Struct3dTowerV2(cfg_s)
            missing, unexpected = m.load_state_dict(
                {k: torch.from_numpy(v.copy()) for k, v in sd.items()}, strict=False
            )
            non_aux_missing = [k for k in missing if not _is_aux_key(k)]
            if non_aux_missing or unexpected:
                raise ValueError(
                    f"PVVEP05 Struct3d parity state_dict mismatch: missing={non_aux_missing}, unexpected={unexpected}"
                )
            m.eval()
            models_s.append(m)
        max_h, max_j, max_hmm, max_ins = 0.0, 0.0, 0.0, 0.0
        for s in s3d_samples:
            b = collate_struct3d_v2_batch([s])
            with torch.no_grad():
                outs = [m(b, return_aux=False) for m in models_s]
            h_pt = np.mean([o.h_i[0, : s.query_len].numpy() for o in outs], axis=0)
            j_pt = np.mean([o.J_ij[0, : s.query_len].numpy() for o in outs], axis=0)
            hmm_pt = np.mean([o.indel_hmm_logits[0, : s.query_len].numpy() for o in outs], axis=0)
            ins_pt = np.mean([o.ins_aa_logits[0, : s.query_len].numpy() for o in outs], axis=0)
            h_np, j_np, hmm_np, ins_np = numpy_infer_pvvep05_struct3d(
                mmap_model,
                base_node_feat=s.base_node_feat,
                coord_n_ca_c_o=s.coord_n_ca_c_o,
                coord_mask=s.coord_mask,
                torsion_pair_contig=s.torsion_pair_contig,
                query_len=s.query_len,
                nbr_idx=s.nbr_idx,
                edge_mask=s.edge_mask,
                has_3d_edge=s.has_3d_edge,
                rev_edge_slot=s.rev_edge_slot,
                same_chain=s.same_chain,
            )
            max_h = max(max_h, float(np.max(np.abs(h_pt - h_np))))
            max_j = max(max_j, float(np.max(np.abs(j_pt - j_np))))
            max_hmm = max(max_hmm, float(np.max(np.abs(hmm_pt - hmm_np))))
            max_ins = max(max_ins, float(np.max(np.abs(ins_pt - ins_np))))
        report["struct3d"] = {
            "max_abs_h_diff": max_h,
            "max_abs_j_diff": max_j,
            "max_abs_indel_hmm_diff": max_hmm,
            "max_abs_ins_aa_diff": max_ins,
        }
        if max(max_h, max_j, max_hmm, max_ins) > parity_tol:
            raise AssertionError(f"PVVEP05 Struct3D parity exceeded {parity_tol}: {report['struct3d']}")

    if evo_ref_cfg is not None and evo_samples:
        cfg_e = EvoTowerV4Config.from_dict(evo_ref_cfg)
        models_e: list[EvoTowerV4] = []
        for sd in evo_state_dicts:
            m = EvoTowerV4(cfg_e)
            m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items()}, strict=False)
            m.eval()
            models_e.append(m)
        max_h, max_j, max_hop, max_de, max_hmm, max_ins = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for s in evo_samples:
            b = collate_evo_v4_batch([s])
            with torch.no_grad():
                outs = [m(b, return_aux=False, materialize_dense_j=True) for m in models_e]
            h_pt = np.mean([o.h_i[0, : s.seq_len].numpy() for o in outs], axis=0)
            j_pt = np.mean([o.J_ij[0, : s.seq_len].numpy() for o in outs], axis=0)
            hmm_pt = np.mean([o.indel_hmm_logits[0, : s.seq_len].numpy() for o in outs], axis=0)
            ins_pt = np.mean([o.ins_aa_logits[0, : s.seq_len].numpy() for o in outs], axis=0)
            from .model_v2 import compute_evo_v4_conditional_and_rms_padded

            de_pt_list = [
                compute_evo_v4_conditional_and_rms_padded(o, b, drop_hopfield=drop_hopfield)[1][0, : s.seq_len].numpy()
                for o in outs
            ]
            de_pt = np.mean(de_pt_list, axis=0)

            h_np, j_np, hop_w_np, hop_g_np, hmm_np, ins_np = numpy_infer_pvvep05_evo(
                mmap_model,
                node_feat=s.node_feat,
                nbr_idx=s.nbr_idx,
                edge_mask=s.edge_mask,
                rev_edge_slot=s.rev_edge_slot,
                apc_mi_val=s.apc_mi_val,
                gauss_dca_frob=s.gauss_dca_frob,
                is_local_seq=s.is_local_seq,
                gdca_u=s.gdca_u,
                gdca_v=s.gdca_v,
                gdca_k_fwd=s.gdca_k_fwd,
                gdca_k_rev=s.gdca_k_rev,
                gdca_j=s.gdca_j,
            )
            _, de_np = numpy_pvvep05_single_mutant_delta_e(
                h_np,
                j_np,
                s.nbr_idx,
                s.edge_mask,
                s.aa_u8,
                hopfield_w=hop_w_np,
                hopfield_gamma_eff=hop_g_np,
            )
            max_h = max(max_h, float(np.max(np.abs(h_pt - h_np))))
            max_j = max(max_j, float(np.max(np.abs(j_pt - j_np))))
            max_de = max(max_de, float(np.max(np.abs(de_pt - de_np))))
            max_hmm = max(max_hmm, float(np.max(np.abs(hmm_pt - hmm_np))))
            max_ins = max(max_ins, float(np.max(np.abs(ins_pt - ins_np))))
            if len(outs) == 1:
                hw_pt = outs[0].hopfield_w[0, : s.seq_len].numpy()
                max_hop = max(max_hop, float(np.max(np.abs(hw_pt - hop_w_np))))
        report["evo_v4"] = {
            "max_abs_h_diff": max_h,
            "max_abs_j_diff": max_j,
            "max_abs_hopfield_w_diff": max_hop,
            "max_abs_delta_e_diff": max_de,
            "max_abs_indel_hmm_diff": max_hmm,
            "max_abs_ins_aa_diff": max_ins,
        }
        if max(max_h, max_j, max_hop, max_de, max_hmm, max_ins) > parity_tol:
            raise AssertionError(f"PVVEP05 EvoTowerV4 parity exceeded {parity_tol}: {report['evo_v4']}")
    return report


def export_pvvep05_binary(
    *,
    struct3d_checkpoints: list[str | Path] | None = None,
    evo_checkpoints: list[str | Path] | None = None,
    out_path: str | Path,
    fusion_weight: float = PVVEP05_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = PVVEP05_DEFAULT_NEFF_RAMP_K,
    rms_eps: float = PVVEP05_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP05_DEFAULT_RMS_MIN_SCALE,
    fusion_cons_lambda: float = PVVEP05_DEFAULT_FUSION_CONS_LAMBDA,
    boltz_wt_gamma0: float = PVVEP05_DEFAULT_BOLTZ_WT_GAMMA0,
    indel_reg_beta: float = PVVEP05_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = PVVEP05_DEFAULT_INDEL_REG_HALF_WIN,
    fusion_gemme_alpha_max: float = PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX,
    fusion_gemme_neff_mid: float = PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID,
    fusion_gemme_gap_power: float = PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
    fusion_phys_ddg_alpha: float = PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA,
    fusion_msa_ic_floor: float = PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR,
    fusion_afdb_pack_k: float = PVVEP05_DEFAULT_FUSION_AFDB_PACK_K,
    default_indel_mode: int | str = PVVEP05_DEFAULT_INDEL_MODE,
    drop_hopfield: bool = False,
    use_raw_weights: bool = False,
    verify_struct3d_samples: list[Any] | None = None,
    verify_evo_samples: list[Any] | None = None,
    auto_synthetic_verify: bool = True,
    out_meta_json: str | Path | None = None,
    parity_tol: float = 5.0e-5,
    max_file_bytes: int = PVVEP05_MAX_FILE_BYTES,
    model_license: str = "CC-BY-NC-4.0",
) -> dict[str, Any]:
    """Exports clean-break 64B-aligned `PVVEP05` (`Struct3dTowerV3` 80D + `EvoTowerV4` 238D, 0 aux heads, <= 16 MiB)."""
    s3d_paths = [Path(p) for p in (struct3d_checkpoints or ())]
    evo_paths = [Path(p) for p in (evo_checkpoints or ())]
    if not s3d_paths and not evo_paths:
        raise ValueError("export_pvvep05_binary requires at least one struct3d or evo checkpoint")
    if len(s3d_paths) > PVVEP05_MAX_MEMBERS or len(evo_paths) > PVVEP05_MAX_MEMBERS:
        raise ValueError(f"PVVEP05 supports at most {PVVEP05_MAX_MEMBERS} members per tower")

    indel_mode_u32 = _parse_pvvep05_indel_mode(default_indel_mode)
    flags = 0
    payload = bytearray()

    s3d_ref_cfg: dict[str, Any] | None = None
    s3d_raw_sds: list[dict[str, np.ndarray]] = []
    s3d_payload_offset = 0
    s3d_stride = 0
    if s3d_paths:
        flags |= PVVEP05_FLAG_HAS_STRUCT3D
        for idx, p in enumerate(s3d_paths):
            cfg, sd = load_checkpoint_weights_for_export(
                p, use_raw_weights=use_raw_weights, expected_arch="pvvep05_struct3d"
            )
            if not bool(cfg.get("use_gnm_dynamics", cfg.get("model_arch") == "pvvep05_struct3d")):
                raise ValueError(f"PVVEP05 Struct3d checkpoint {p.name} must have use_gnm_dynamics=True (80D)")
            if s3d_ref_cfg is None:
                s3d_ref_cfg = cfg
            else:
                for k in (
                    "hidden_dim",
                    "msg_dim",
                    "ffn_dim",
                    "j_head_hidden",
                    "global_ctx_bottleneck",
                    "num_layers",
                    "k_neighbors",
                    "partner_k_neighbors",
                    "max_partner_nodes",
                    "num_rbf",
                    "max_rel_pos",
                ):
                    if int(cfg[k]) != int(s3d_ref_cfg[k]):
                        raise ValueError(f"Struct3d member {idx} mismatch on {k}")
            s3d_raw_sds.append(sd)
        assert s3d_ref_cfg is not None
        s3d_edge_in = compute_pvvep05_struct3d_edge_in_dim(int(s3d_ref_cfg["num_rbf"]), int(s3d_ref_cfg["max_rel_pos"]))
        s3d_specs = _tensor_specs_for_pvvep02_struct3d(
            hidden_dim=int(s3d_ref_cfg["hidden_dim"]),
            msg_dim=int(s3d_ref_cfg["msg_dim"]),
            ffn_dim=int(s3d_ref_cfg["ffn_dim"]),
            j_head_hidden=int(s3d_ref_cfg["j_head_hidden"]),
            global_ctx_bottleneck=int(s3d_ref_cfg["global_ctx_bottleneck"]),
            num_layers=int(s3d_ref_cfg["num_layers"]),
            node_in_dim=PVVEP05_STRUCT3D_NODE_IN_DIM,
            edge_in_dim=s3d_edge_in,
        )
        _, s3d_stride = compute_member_layout(s3d_specs)
        s3d_payload_offset = PVVEP05_HEADER_BYTES + len(payload)
        for idx, sd in enumerate(s3d_raw_sds):
            _pack_member_into_payload(payload, sd, s3d_specs, s3d_stride, f"s3d_v3[{idx}]")

    evo_ref_cfg: dict[str, Any] | None = None
    evo_raw_sds: list[dict[str, np.ndarray]] = []
    evo_payload_offset = 0
    evo_stride = 0
    use_gdca_skip = False
    if evo_paths:
        flags |= PVVEP05_FLAG_HAS_EVO
        for idx, p in enumerate(evo_paths):
            cfg, sd = load_checkpoint_weights_for_export(
                p, use_raw_weights=use_raw_weights, expected_arch="pvvep04_evo"
            )
            if evo_ref_cfg is None:
                evo_ref_cfg = cfg
            else:
                for k in (
                    "hidden_dim",
                    "msg_dim",
                    "ffn_dim",
                    "j_head_hidden",
                    "global_ctx_bottleneck",
                    "num_layers",
                    "k_neighbors",
                    "max_rel_pos",
                    "j_low_rank",
                    "hopfield_rank",
                ):
                    if int(cfg[k]) != int(evo_ref_cfg[k]):
                        raise ValueError(f"EvoV4 member {idx} mismatch on {k}")
                if bool(cfg.get("use_gauss_dca_skip", False)) != bool(evo_ref_cfg.get("use_gauss_dca_skip", False)):
                    raise ValueError(f"EvoV4 member {idx} mismatch on use_gauss_dca_skip")
            evo_raw_sds.append(sd)
        assert evo_ref_cfg is not None
        use_gdca_skip = bool(evo_ref_cfg.get("use_gauss_dca_skip", False))
        if use_gdca_skip:
            flags |= PVVEP05_FLAG_EVO_USE_GAUSS_DCA_SKIP
        evo_edge_in = compute_pvvep05_evo_edge_in_dim(int(evo_ref_cfg["max_rel_pos"]))
        evo_specs = _tensor_specs_for_pvvep05_evo(
            hidden_dim=int(evo_ref_cfg["hidden_dim"]),
            msg_dim=int(evo_ref_cfg["msg_dim"]),
            ffn_dim=int(evo_ref_cfg["ffn_dim"]),
            j_head_hidden=int(evo_ref_cfg["j_head_hidden"]),
            global_ctx_bottleneck=int(evo_ref_cfg["global_ctx_bottleneck"]),
            num_layers=int(evo_ref_cfg["num_layers"]),
            node_in_dim=PVVEP05_EVO_NODE_IN_DIM,
            edge_in_dim=evo_edge_in,
            j_low_rank=int(evo_ref_cfg.get("j_low_rank", PVVEP05_DEFAULT_J_LOW_RANK)),
            hopfield_rank=int(evo_ref_cfg.get("hopfield_rank", PVVEP05_DEFAULT_HOPFIELD_RANK)),
            pssm_skip_hidden=int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP05_DEFAULT_PSSM_SKIP_HIDDEN)),
            clade_skip_hidden=int(evo_ref_cfg.get("clade_skip_hidden", PVVEP05_DEFAULT_CLADE_SKIP_HIDDEN)),
            boltz_skip_hidden=int(evo_ref_cfg.get("boltz_skip_hidden", PVVEP05_DEFAULT_BOLTZ_SKIP_HIDDEN)),
            use_gauss_dca_skip=use_gdca_skip,
            gauss_dca_skip_hidden=int(evo_ref_cfg.get("gauss_dca_skip_hidden", PVVEP05_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)),
        )
        _, evo_stride = compute_member_layout(evo_specs)
        evo_payload_offset = PVVEP05_HEADER_BYTES + len(payload)
        for idx, sd in enumerate(evo_raw_sds):
            export_sd = _prepare_evo_v4_export_state_dict(
                sd, use_gauss_dca_skip=use_gdca_skip, drop_hopfield=drop_hopfield
            )
            _pack_member_into_payload(payload, export_sd, evo_specs, evo_stride, f"evo_v4[{idx}]")

    payload_bytes = bytes(payload)
    total_file_bytes = PVVEP05_HEADER_BYTES + len(payload_bytes)
    if max_file_bytes > 0 and total_file_bytes > max_file_bytes:
        raise ValueError(
            f"PVVEP05 binary size {total_file_bytes} B ({total_file_bytes / (1024**2):.2f} MiB) "
            f"exceeds budget {max_file_bytes} B ({max_file_bytes / (1024**2):.2f} MiB)"
        )

    header = Pvvep05Header(
        flags=flags,
        payload_offset=PVVEP05_HEADER_BYTES,
        payload_bytes=len(payload_bytes),
        s3d_payload_offset=s3d_payload_offset,
        s3d_member_stride_bytes=s3d_stride,
        evo_payload_offset=evo_payload_offset,
        evo_member_stride_bytes=evo_stride,
        payload_crc32c=crc32c(payload_bytes),
        header_crc32c=0,
        payload_sha256=hashlib.sha256(payload_bytes).digest(),
        num_members_3d=len(s3d_paths),
        s3d_hidden_dim=int(s3d_ref_cfg["hidden_dim"]) if s3d_ref_cfg else 0,
        s3d_msg_dim=int(s3d_ref_cfg["msg_dim"]) if s3d_ref_cfg else 0,
        s3d_ffn_dim=int(s3d_ref_cfg["ffn_dim"]) if s3d_ref_cfg else 0,
        s3d_j_head_hidden=int(s3d_ref_cfg["j_head_hidden"]) if s3d_ref_cfg else 0,
        s3d_global_ctx_bottleneck=int(s3d_ref_cfg["global_ctx_bottleneck"]) if s3d_ref_cfg else 0,
        s3d_num_layers=int(s3d_ref_cfg["num_layers"]) if s3d_ref_cfg else 0,
        s3d_k_neighbors=int(s3d_ref_cfg["k_neighbors"]) if s3d_ref_cfg else 0,
        s3d_partner_k_neighbors=int(s3d_ref_cfg["partner_k_neighbors"]) if s3d_ref_cfg else 0,
        s3d_max_partner_nodes=int(s3d_ref_cfg["max_partner_nodes"]) if s3d_ref_cfg else 0,
        s3d_num_rbf=int(s3d_ref_cfg["num_rbf"]) if s3d_ref_cfg else 0,
        s3d_max_rel_pos=int(s3d_ref_cfg["max_rel_pos"]) if s3d_ref_cfg else 0,
        s3d_node_in_dim=PVVEP05_STRUCT3D_NODE_IN_DIM if s3d_ref_cfg else 0,
        s3d_edge_in_dim=(
            compute_pvvep05_struct3d_edge_in_dim(int(s3d_ref_cfg["num_rbf"]), int(s3d_ref_cfg["max_rel_pos"]))
            if s3d_ref_cfg
            else 0
        ),
        s3d_num_indel_hmm_channels=NUM_INDEL_HMM_CHANNELS if s3d_ref_cfg else 0,
        s3d_aux_exported=0,
        s3d_rbf_d_min=float(s3d_ref_cfg.get("rbf_d_min", VEP_RBF_D_MIN)) if s3d_ref_cfg else 0.0,
        s3d_rbf_d_max=float(s3d_ref_cfg.get("rbf_d_max", VEP_RBF_D_MAX)) if s3d_ref_cfg else 0.0,
        s3d_partner_cutoff_angstrom=(
            float(s3d_ref_cfg.get("partner_cutoff_angstrom", PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM))
            if s3d_ref_cfg
            else 0.0
        ),
        s3d_ln_eps=float(s3d_ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS)) if s3d_ref_cfg else 0.0,
        num_members_evo=len(evo_paths),
        evo_hidden_dim=int(evo_ref_cfg["hidden_dim"]) if evo_ref_cfg else 0,
        evo_msg_dim=int(evo_ref_cfg["msg_dim"]) if evo_ref_cfg else 0,
        evo_ffn_dim=int(evo_ref_cfg["ffn_dim"]) if evo_ref_cfg else 0,
        evo_j_head_hidden=int(evo_ref_cfg["j_head_hidden"]) if evo_ref_cfg else 0,
        evo_global_ctx_bottleneck=int(evo_ref_cfg["global_ctx_bottleneck"]) if evo_ref_cfg else 0,
        evo_num_layers=int(evo_ref_cfg["num_layers"]) if evo_ref_cfg else 0,
        evo_k_neighbors=int(evo_ref_cfg["k_neighbors"]) if evo_ref_cfg else 0,
        evo_node_in_dim=PVVEP05_EVO_NODE_IN_DIM if evo_ref_cfg else 0,
        evo_edge_in_dim=(
            compute_pvvep05_evo_edge_in_dim(int(evo_ref_cfg["max_rel_pos"])) if evo_ref_cfg else 0
        ),
        evo_max_rel_pos=int(evo_ref_cfg["max_rel_pos"]) if evo_ref_cfg else 0,
        evo_j_low_rank=int(evo_ref_cfg.get("j_low_rank", PVVEP05_DEFAULT_J_LOW_RANK)) if evo_ref_cfg else 0,
        evo_hopfield_rank=int(evo_ref_cfg.get("hopfield_rank", PVVEP05_DEFAULT_HOPFIELD_RANK)) if evo_ref_cfg else 0,
        evo_pssm_skip_hidden=(
            int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP05_DEFAULT_PSSM_SKIP_HIDDEN)) if evo_ref_cfg else 0
        ),
        evo_clade_skip_hidden=(
            int(evo_ref_cfg.get("clade_skip_hidden", PVVEP05_DEFAULT_CLADE_SKIP_HIDDEN)) if evo_ref_cfg else 0
        ),
        evo_boltz_skip_hidden=(
            int(evo_ref_cfg.get("boltz_skip_hidden", PVVEP05_DEFAULT_BOLTZ_SKIP_HIDDEN)) if evo_ref_cfg else 0
        ),
        evo_gauss_dca_skip_hidden=(
            int(evo_ref_cfg.get("gauss_dca_skip_hidden", PVVEP05_DEFAULT_GAUSS_DCA_SKIP_HIDDEN))
            if (evo_ref_cfg and use_gdca_skip)
            else 0
        ),
        evo_aux_exported=0,
        evo_ln_eps=float(evo_ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS)) if evo_ref_cfg else 0.0,
        evo_pssm_skip_eps=(
            float(evo_ref_cfg.get("pssm_skip_eps", PVVEP05_DEFAULT_PSSM_SKIP_EPS)) if evo_ref_cfg else 0.0
        ),
        evo_pssm_skip_max_scale=(
            float(evo_ref_cfg.get("pssm_skip_max_scale", PVVEP05_DEFAULT_PSSM_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0
        ),
        evo_clade_skip_max_scale=(
            float(evo_ref_cfg.get("clade_skip_max_scale", PVVEP05_DEFAULT_CLADE_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0
        ),
        evo_boltz_skip_max_scale=(
            float(evo_ref_cfg.get("boltz_skip_max_scale", PVVEP05_DEFAULT_BOLTZ_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0
        ),
        evo_gauss_dca_skip_max_scale=(
            float(evo_ref_cfg.get("gauss_dca_skip_max_scale", PVVEP05_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE))
            if (evo_ref_cfg and use_gdca_skip)
            else 0.0
        ),
        evo_ctmc_k=float(evo_ref_cfg.get("ctmc_k", PVVEP05_DEFAULT_CTMC_K)) if evo_ref_cfg else 0.0,
        evo_js_shrink_k=float(evo_ref_cfg.get("js_shrink_k", PVVEP05_DEFAULT_JS_SHRINK_K)) if evo_ref_cfg else 0.0,
        evo_reserved_f32=0.0,
        ensemble_combine_mode=PVVEP05_ENSEMBLE_MEAN_POTTS,
        weight_dtype=PVVEP05_WEIGHT_DTYPE_FP32_BLIS,
        indel_reg_half_win=int(indel_reg_half_win),
        fusion_weight=float(fusion_weight),
        neff_ramp_k=float(neff_ramp_k),
        rms_eps=float(rms_eps),
        rms_min_scale=float(rms_min_scale),
        fusion_cons_lambda=float(fusion_cons_lambda),
        boltz_wt_gamma0=float(boltz_wt_gamma0),
        indel_reg_beta=float(indel_reg_beta),
        fusion_gemme_alpha_max=float(fusion_gemme_alpha_max),
        fusion_gemme_neff_mid=float(fusion_gemme_neff_mid),
        fusion_gemme_gap_power=float(fusion_gemme_gap_power),
        fusion_phys_ddg_alpha=float(fusion_phys_ddg_alpha),
        fusion_msa_ic_floor=float(fusion_msa_ic_floor),
        fusion_afdb_pack_k=float(fusion_afdb_pack_k),
        default_indel_mode=indel_mode_u32,
    )
    packed_hdr = header.pack()
    # Fail-closed validation of all header invariants before touching disk
    Pvvep05Header.unpack_and_validate(packed_hdr)

    s3d_verify = list(verify_struct3d_samples) if verify_struct3d_samples else []
    evo_verify = list(verify_evo_samples) if verify_evo_samples else []
    if auto_synthetic_verify:
        if s3d_ref_cfg is not None and not s3d_verify:
            s3d_verify = [_build_synthetic_pvvep02_struct3d_sample(s3d_ref_cfg)]
        if evo_ref_cfg is not None and not evo_verify:
            evo_verify = [_build_synthetic_pvvep05_evo_sample(evo_ref_cfg)]

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".tmp_{out_p.name}.{os.getpid()}")
    parity_report: dict[str, Any] = {}
    try:
        with open(tmp_p, "wb") as fh:
            fh.write(packed_hdr)
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        with MmapPvvep05Model(tmp_p, verify_checksums=True) as mmap_model:
            if s3d_verify or evo_verify:
                parity_report = _verify_pvvep05_pytorch_vs_numpy_parity(
                    mmap_model=mmap_model,
                    s3d_ref_cfg=s3d_ref_cfg,
                    s3d_state_dicts=s3d_raw_sds,
                    s3d_samples=s3d_verify,
                    evo_ref_cfg=evo_ref_cfg,
                    evo_state_dicts=evo_raw_sds,
                    evo_samples=evo_verify,
                    parity_tol=parity_tol,
                    drop_hopfield=drop_hopfield,
                )
        os.replace(tmp_p, out_p)
        _fsync_parent_dir(out_p)
    except BaseException:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        raise

    full_sha256 = _sha256_file_stream(out_p)
    with MmapPvvep05Model(out_p, verify_checksums=True) as final_m:
        meta = final_m.header.to_metadata_dict()
    meta["file_bytes"] = out_p.stat().st_size
    meta["file_sha256_hex"] = full_sha256
    meta["weights_source"] = "raw" if use_raw_weights else "ema_if_present"
    meta["struct3d_checkpoints"] = [str(p) for p in s3d_paths]
    meta["evo_checkpoints"] = [str(p) for p in evo_paths]
    meta["evo_drop_hopfield"] = bool(drop_hopfield)
    meta["model_license"] = model_license
    meta["license_document"] = "LICENSE-MODEL.md"
    meta["commercial_license_contact"] = "support@rexceltech.com"
    meta["parity"] = parity_report
    if out_meta_json is not None:
        _write_json_atomic(out_meta_json, meta)
    return meta


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Export PVVEP01 (--checkpoints) or PVVEP02 (--struct3d-checkpoints / --evo-checkpoints) to 64B-aligned BLIS binary."
    )
    parser.add_argument("--checkpoints", nargs="+", default=None, help="PVVEP01: 1..=5 .pt checkpoint paths")
    parser.add_argument(
        "--struct3d-checkpoints",
        nargs="+",
        default=None,
        help="PVVEP02: 1..=5 Struct3dTowerV2 .pt checkpoint paths",
    )
    parser.add_argument(
        "--evo-checkpoints",
        nargs="+",
        default=None,
        help="PVVEP02: 1..=5 EvoTowerV2 .pt checkpoint paths",
    )
    parser.add_argument("--out", required=True, help="Output .pvvep binary path")
    parser.add_argument(
        "--fusion-mode",
        choices=("per_residue_convex", "global", "c3d_gated_additive", "c3d_gated_additive_cons"),
        default="per_residue_convex",
        help="PVVEP02 late-fusion mode (default: per_residue_convex)",
    )
    parser.add_argument(
        "--fusion-cons-lambda",
        type=float,
        default=None,
        help=f"PVVEP02 conservation-gating lambda in [0, 1] for fusion_mode=c3d_gated_additive_cons (default: {PVVEP02_DEFAULT_FUSION_CONS_LAMBDA} when mode 3, else 0.0)",
    )
    parser.add_argument(
        "--fusion-gemme-alpha",
        type=float,
        default=PVVEP02_DEFAULT_FUSION_GEMME_ALPHA,
        help=f"PVVEP02 v3.1 hybrid Prod Rust GEMME + EvoTower blend weight alpha in [0, 1] (default: {PVVEP02_DEFAULT_FUSION_GEMME_ALPHA})",
    )
    parser.add_argument(
        "--fusion-weight",
        type=float,
        default=PVVEP02_DEFAULT_FUSION_WEIGHT,
        help=f"PVVEP02 late-fusion weight w (default: {PVVEP02_DEFAULT_FUSION_WEIGHT})",
    )
    parser.add_argument(
        "--neff-ramp-k",
        type=float,
        default=PVVEP02_DEFAULT_NEFF_RAMP_K,
        help=f"PVVEP02 N_eff depth-gate ramp k (default: {PVVEP02_DEFAULT_NEFF_RAMP_K})",
    )
    parser.add_argument(
        "--rms-eps",
        type=float,
        default=PVVEP02_DEFAULT_RMS_EPS,
        help=f"PVVEP02 RMS scale epsilon (default: {PVVEP02_DEFAULT_RMS_EPS})",
    )
    parser.add_argument(
        "--rms-min-scale",
        type=float,
        default=PVVEP02_DEFAULT_RMS_MIN_SCALE,
        help=f"PVVEP02 RMS scale floor (default: {PVVEP02_DEFAULT_RMS_MIN_SCALE})",
    )
    parser.add_argument(
        "--shards-dir",
        default=None,
        help="Optional PVVSHD01 (for PVVEP01) or PVVSHD02 (for PVVEP02) shard dir for real-protein parity verification",
    )
    parser.add_argument("--val-fold", type=int, default=1, help="Fold used to sample parity cases (<0 disables filter)")
    parser.add_argument("--out-meta-json", default=None, help="Optional metadata JSON path")
    parser.add_argument("--out-golden-json", default=None, help="Optional golden parity JSON path (PVVEP01)")
    parser.add_argument("--use-raw-weights", action="store_true", help="Export raw weights instead of EMA shadows")
    parser.add_argument("--parity-tol", type=float, default=1.0e-4, help="Max allowed |Delta| between PyTorch and NumPy")
    parser.add_argument(
        "--model-license",
        default="CC-BY-NC-4.0",
        help="SPDX license identifier stamped into exported metadata JSON (default: CC-BY-NC-4.0)",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "pvvep02", "pvvep05"),
        default="auto",
        help="Output dual-tower binary format (default: auto-detect pvvep05 when struct3d is pvvep05_struct3d or evo is pvvep04_evo)",
    )
    parser.add_argument(
        "--boltz-wt-gamma0",
        type=float,
        default=PVVEP05_DEFAULT_BOLTZ_WT_GAMMA0,
        help=f"PVVEP05 Bayesian WT prior gamma0 (default: {PVVEP05_DEFAULT_BOLTZ_WT_GAMMA0})",
    )
    parser.add_argument(
        "--indel-reg-beta",
        type=float,
        default=PVVEP05_DEFAULT_INDEL_REG_BETA,
        help=f"PVVEP05 S2 indel Boltzmann register inverse temperature beta (default: {PVVEP05_DEFAULT_INDEL_REG_BETA})",
    )
    parser.add_argument(
        "--indel-reg-half-win",
        type=int,
        default=PVVEP05_DEFAULT_INDEL_REG_HALF_WIN,
        help=f"PVVEP05 S2 indel register shift half-window R (default: {PVVEP05_DEFAULT_INDEL_REG_HALF_WIN})",
    )
    parser.add_argument(
        "--fusion-gemme-alpha-max",
        type=float,
        default=PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX,
        help=f"PVVEP05 analytical GEMME max blend weight in [0, 1] (default: {PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX})",
    )
    parser.add_argument(
        "--fusion-gemme-neff-mid",
        type=float,
        default=PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID,
        help=f"PVVEP05 analytical GEMME N_eff midpoint > 0 (default: {PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID})",
    )
    parser.add_argument(
        "--fusion-gemme-gap-power",
        type=float,
        default=PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
        help=f"PVVEP05 analytical GEMME gap attenuation exponent >= 0 (default: {PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER})",
    )
    parser.add_argument(
        "--fusion-phys-ddg-alpha",
        type=float,
        default=PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA,
        help=f"PVVEP05 analytical Phys-ddG blend weight in [0, 1] (default: {PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA})",
    )
    parser.add_argument(
        "--fusion-msa-ic-floor",
        type=float,
        default=PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR,
        help=f"PVVEP05 MSA information-content gate floor in [0, 1] (default: {PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR})",
    )
    parser.add_argument(
        "--fusion-afdb-pack-k",
        type=float,
        default=PVVEP05_DEFAULT_FUSION_AFDB_PACK_K,
        help=f"PVVEP05 AF2 non-local C-alpha packing gate k >= 0 (default: {PVVEP05_DEFAULT_FUSION_AFDB_PACK_K})",
    )
    parser.add_argument(
        "--default-indel-mode",
        choices=(
            "pure-potts",
            "pure_potts",
            "hybrid",
            "hybrid-s2",
            "hybrid_s2",
            "unified-mdi",
            "unified_mdi",
            "0",
            "1",
            "2",
        ),
        default="hybrid",
        help="PVVEP05 default indel scoring mode stamped in header [356..360): 0=pure_potts, 1=hybrid_s2, 2=unified_mdi (default: hybrid)",
    )
    parser.add_argument(
        "--drop-hopfield",
        action="store_true",
        help="PVVEP05: export exact hopfield_gamma=0.0 when Hopfield acts as a training-only clade de-confounder",
    )
    args = parser.parse_args()

    is_v1 = bool(args.checkpoints)
    is_v2 = bool(args.struct3d_checkpoints or args.evo_checkpoints)
    if is_v1 == is_v2:
        parser.error(
            "Specify either --checkpoints (for PVVEP01) OR --struct3d-checkpoints / --evo-checkpoints (for PVVEP02/05), not both or neither."
        )

    if is_v2:
        # Auto-detect PVVEP05 when --format pvvep05, struct3d is pvvep05_struct3d, or evo is pvvep04_evo
        use_v5 = args.format == "pvvep05"
        if args.format == "auto":
            if args.struct3d_checkpoints:
                first_s3d_cfg, _ = load_checkpoint_weights_for_export(
                    args.struct3d_checkpoints[0], use_raw_weights=args.use_raw_weights
                )
                if first_s3d_cfg.get("model_arch") == "pvvep05_struct3d":
                    use_v5 = True
            if (not use_v5) and args.evo_checkpoints:
                first_evo_cfg, _ = load_checkpoint_weights_for_export(
                    args.evo_checkpoints[0], use_raw_weights=args.use_raw_weights
                )
                if first_evo_cfg.get("model_arch") == "pvvep04_evo":
                    use_v5 = True

        if use_v5:
            s3d_samples_v5: list[Any] = []
            evo_samples_v5: list[Any] = []
            if args.shards_dir is not None:
                from .constants import AuxPresenceFlags
                from .dataset import PvvshdCorpus
                from .features import ModalityDropoutConfig
                from .model_v2 import (
                    EvoTowerV4Config,
                    Struct3dTowerV2Config,
                    build_evo_v4_sample_numpy,
                    build_struct3d_v2_sample_numpy,
                )

                s3d_cfg_v5 = (
                    Struct3dTowerV2Config.from_dict(
                        load_checkpoint_weights_for_export(
                            args.struct3d_checkpoints[0],
                            use_raw_weights=args.use_raw_weights,
                            expected_arch="pvvep05_struct3d",
                        )[0]
                    )
                    if args.struct3d_checkpoints
                    else None
                )
                evo_cfg_v5 = (
                    EvoTowerV4Config.from_dict(
                        load_checkpoint_weights_for_export(
                            args.evo_checkpoints[0],
                            use_raw_weights=args.use_raw_weights,
                            expected_arch="pvvep04_evo",
                        )[0]
                    )
                    if args.evo_checkpoints
                    else None
                )
                folds_arg = {args.val_fold} if args.val_fold >= 0 else None
                drop_cfg = ModalityDropoutConfig()
                with PvvshdCorpus(args.shards_dir, folds=folds_arg) as corpus:
                    chosen_s3d = None
                    chosen_evo = None
                    for i in range(min(len(corpus), 256)):
                        s = corpus[i]
                        rec = s.record
                        flags_r = int(rec["aux_flags"])
                        has_3d = (flags_r & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
                        has_msa = (flags_r & int(AuxPresenceFlags.HAS_MSA)) != 0
                        seq_len = int(rec["seq_len"])
                        if s3d_cfg_v5 is not None and has_3d and seq_len <= 256 and chosen_s3d is None:
                            chosen_s3d = s
                        if evo_cfg_v5 is not None and has_msa and seq_len <= 256 and chosen_evo is None:
                            chosen_evo = s
                        if (s3d_cfg_v5 is None or chosen_s3d is not None) and (
                            evo_cfg_v5 is None or chosen_evo is not None
                        ):
                            break
                    if s3d_cfg_v5 is not None and chosen_s3d is not None:
                        s3d_samples_v5.append(
                            build_struct3d_v2_sample_numpy(
                                chosen_s3d,
                                is_training=False,
                                model_cfg=s3d_cfg_v5,
                                dropout_cfg=drop_cfg,
                                partner_dropout_prob=0.0,
                                pocket_dropout_prob=0.0,
                            )
                        )
                    if evo_cfg_v5 is not None and chosen_evo is not None:
                        evo_samples_v5.append(
                            build_evo_v4_sample_numpy(
                                chosen_evo,
                                is_training=False,
                                model_cfg=evo_cfg_v5,
                                dropout_cfg=drop_cfg,
                                boltz_wt_gamma0=args.boltz_wt_gamma0,
                            )
                        )
                    del chosen_s3d, chosen_evo

            cons_lam = (
                PVVEP05_DEFAULT_FUSION_CONS_LAMBDA
                if args.fusion_cons_lambda is None
                else float(args.fusion_cons_lambda)
            )
            meta_v5 = export_pvvep05_binary(
                struct3d_checkpoints=args.struct3d_checkpoints,
                evo_checkpoints=args.evo_checkpoints,
                out_path=args.out,
                fusion_weight=args.fusion_weight,
                neff_ramp_k=args.neff_ramp_k,
                rms_eps=args.rms_eps,
                rms_min_scale=args.rms_min_scale,
                fusion_cons_lambda=cons_lam,
                boltz_wt_gamma0=args.boltz_wt_gamma0,
                indel_reg_beta=args.indel_reg_beta,
                indel_reg_half_win=args.indel_reg_half_win,
                fusion_gemme_alpha_max=args.fusion_gemme_alpha_max,
                fusion_gemme_neff_mid=args.fusion_gemme_neff_mid,
                fusion_gemme_gap_power=args.fusion_gemme_gap_power,
                fusion_phys_ddg_alpha=args.fusion_phys_ddg_alpha,
                fusion_msa_ic_floor=args.fusion_msa_ic_floor,
                fusion_afdb_pack_k=args.fusion_afdb_pack_k,
                default_indel_mode=args.default_indel_mode,
                drop_hopfield=args.drop_hopfield,
                use_raw_weights=args.use_raw_weights,
                verify_struct3d_samples=s3d_samples_v5 or None,
                verify_evo_samples=evo_samples_v5 or None,
                out_meta_json=args.out_meta_json,
                parity_tol=args.parity_tol,
                model_license=args.model_license,
            )
            print(json.dumps(meta_v5, indent=2))
            return

        s3d_samples: list[Any] = []
        evo_samples: list[Any] = []
        if args.shards_dir is not None:
            from .constants import AuxPresenceFlags
            from .dataset import PvvshdCorpus
            from .features import ModalityDropoutConfig
            from .model_v2 import (
                EvoTowerV2Config,
                Struct3dTowerV2Config,
                build_evo_v2_sample_numpy,
                build_struct3d_v2_sample_numpy,
            )

            s3d_cfg = (
                Struct3dTowerV2Config.from_dict(
                    load_checkpoint_weights_for_export(
                        args.struct3d_checkpoints[0],
                        use_raw_weights=args.use_raw_weights,
                        expected_arch="pvvep02_struct3d",
                    )[0]
                )
                if args.struct3d_checkpoints
                else None
            )
            evo_cfg = (
                EvoTowerV2Config.from_dict(
                    load_checkpoint_weights_for_export(
                        args.evo_checkpoints[0],
                        use_raw_weights=args.use_raw_weights,
                        expected_arch="pvvep02_evo",
                    )[0]
                )
                if args.evo_checkpoints
                else None
            )
            folds_arg = {args.val_fold} if args.val_fold >= 0 else None
            drop_cfg = ModalityDropoutConfig()
            with PvvshdCorpus(args.shards_dir, folds=folds_arg) as corpus:
                chosen_s3d = None
                chosen_evo = None
                for i in range(min(len(corpus), 256)):
                    s = corpus[i]
                    rec = s.record
                    flags_r = int(rec["aux_flags"])
                    has_3d = (flags_r & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
                    has_msa = (flags_r & int(AuxPresenceFlags.HAS_MSA)) != 0
                    seq_len = int(rec["seq_len"])
                    if s3d_cfg is not None and has_3d and seq_len <= 256:
                        has_partner = int(rec["partner_count"]) > 0
                        if has_partner:
                            chosen_s3d = s
                        elif chosen_s3d is None:
                            chosen_s3d = s
                    if evo_cfg is not None and has_msa and seq_len <= 256 and chosen_evo is None:
                        chosen_evo = s
                    if (s3d_cfg is None or (chosen_s3d is not None and int(chosen_s3d.record["partner_count"]) > 0)) and (
                        evo_cfg is None or chosen_evo is not None
                    ):
                        break
                if s3d_cfg is not None and chosen_s3d is not None:
                    s3d_samples.append(
                        build_struct3d_v2_sample_numpy(
                            chosen_s3d,
                            is_training=False,
                            model_cfg=s3d_cfg,
                            dropout_cfg=drop_cfg,
                            partner_dropout_prob=0.0,
                            pocket_dropout_prob=0.0,
                        )
                    )
                if evo_cfg is not None and chosen_evo is not None:
                    evo_samples.append(
                        build_evo_v2_sample_numpy(
                            chosen_evo,
                            is_training=False,
                            model_cfg=evo_cfg,
                            dropout_cfg=drop_cfg,
                        )
                    )
                del chosen_s3d, chosen_evo

        meta = export_pvvep02_binary(
            struct3d_checkpoints=args.struct3d_checkpoints,
            evo_checkpoints=args.evo_checkpoints,
            out_path=args.out,
            fusion_mode=args.fusion_mode,
            fusion_weight=args.fusion_weight,
            neff_ramp_k=args.neff_ramp_k,
            rms_eps=args.rms_eps,
            rms_min_scale=args.rms_min_scale,
            fusion_cons_lambda=args.fusion_cons_lambda,
            fusion_gemme_alpha=args.fusion_gemme_alpha,
            use_raw_weights=args.use_raw_weights,
            verify_struct3d_samples=s3d_samples or None,
            verify_evo_samples=evo_samples or None,
            out_meta_json=args.out_meta_json,
            parity_tol=args.parity_tol,
            model_license=args.model_license,
        )
        print(json.dumps(meta, indent=2))
        return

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
