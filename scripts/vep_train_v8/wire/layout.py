# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` 64B-aligned BLIS tensor layout & zero-copy mmap member views for `PVVEP08`.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

import math
import mmap
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..constants import (
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    PVVEP08_ALIGN,
    PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP08_DEFAULT_HOPFIELD_RANK,
    PVVEP08_DEFAULT_J_LOW_RANK,
    PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_EVO_NODE_IN_DIM,
    PVVEP08_EVO_SKIP_GATE_IN_DIM,
    PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,
    PVVEP08_STRUCT3D_NODE_IN_DIM,
    compute_yang_gamma4_rates_numpy,
)


def align64(byte_len: int) -> int:
    """Rounds `byte_len` upward to the next 64-byte cache-line boundary."""
    return ((int(byte_len) + PVVEP08_ALIGN - 1) // PVVEP08_ALIGN) * PVVEP08_ALIGN


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Single tensor entry inside a 64B-aligned `PVVEP08` member payload."""

    name: str
    numel: int
    packed_linear_shape: tuple[int, int] | None = None
    raw_shape: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class PvvepMemberView:
    """Zero-copy read-only tensor dictionary for one `PVVEP08` member (`owndata == False`)."""

    tensors: dict[str, npt.NDArray[np.float32]]
    tensor_offsets: dict[str, int]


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


def tensor_specs_struct3d_v4(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    edge_in_dim: int,
    node_in_dim: int = PVVEP08_STRUCT3D_NODE_IN_DIM,
) -> tuple[TensorSpec, ...]:
    """Canonical ordered tensor specs for one `Struct3dTowerV4` member inside `PVVEP08`."""
    d, m, ffn, jh, gb = hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck
    specs: list[TensorSpec] = []
    specs.extend(_lin_specs("node_proj", d, node_in_dim, True))
    specs.extend(_ln_specs("node_ln", d))
    specs.extend(_lin_specs("edge_proj", d, edge_in_dim, True))
    specs.extend(_ln_specs("edge_ln", d))
    for layer_idx in range(num_layers):
        specs.extend(_mpnn_layer_specs(f"layers.{layer_idx}", d, m, ffn, gb))
    specs.extend(_ln_specs("out_node_ln", d))
    specs.extend(_ln_specs("out_edge_ln", d))
    specs.extend(_lin_specs("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(_lin_specs("head_j1", jh, d, True))
    specs.extend(_lin_specs("head_j2", NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, True))
    specs.extend(_lin_specs("head_indel_hmm", NUM_INDEL_HMM_CHANNELS, d, True))
    specs.append(TensorSpec("indel_hb_weights", 2, raw_shape=(2,)))
    specs.extend(_lin_specs("head_ins_aa", NUM_AA_CHANNELS, d, True))
    specs.append(
        TensorSpec(
            "s3d_phys_skip_weights",
            PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,
            raw_shape=(PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,),
        )
    )
    return tuple(specs)


def tensor_specs_evo_v6(
    *,
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
    num_layers: int,
    edge_in_dim: int,
    node_in_dim: int = PVVEP08_EVO_NODE_IN_DIM,
    j_low_rank: int = PVVEP08_DEFAULT_J_LOW_RANK,
    hopfield_rank: int = PVVEP08_DEFAULT_HOPFIELD_RANK,
    pssm_skip_hidden: int = PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN,
    clade_skip_hidden: int = PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN,
    boltz_skip_hidden: int = PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN,
    use_gauss_dca_skip: bool = False,
    gauss_dca_skip_hidden: int = PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
) -> tuple[TensorSpec, ...]:
    """Canonical ordered tensor specs for one `EvoTowerV6` member inside `PVVEP08`."""
    d, m, ffn, jh, gb = hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck
    r, r_phy = int(j_low_rank), int(hopfield_rank)
    sym_r = (r * (r + 1)) // 2
    anti_r = (r * (r - 1)) // 2

    specs: list[TensorSpec] = []
    specs.extend(_lin_specs("node_proj", d, int(node_in_dim), True))
    specs.extend(_ln_specs("node_ln", d))
    specs.extend(_lin_specs("edge_proj", d, int(edge_in_dim), True))
    specs.extend(_ln_specs("edge_ln", d))
    for layer_idx in range(num_layers):
        specs.extend(_mpnn_layer_specs(f"layers.{layer_idx}", d, m, ffn, gb))
    specs.extend(_ln_specs("out_node_ln", d))
    specs.extend(_ln_specs("out_edge_ln", d))
    specs.extend(_lin_specs("head_h", NUM_AA_CHANNELS, d, True))
    specs.extend(_lin_specs("head_j1", jh, d, True))
    specs.append(TensorSpec("j_u_dc", NUM_AA_CHANNELS * r, raw_shape=(NUM_AA_CHANNELS, r)))
    specs.extend(_lin_specs("head_c_sym", sym_r, jh, True))
    if anti_r > 0:
        specs.extend(_lin_specs("head_c_anti", anti_r, jh, False))
    if r_phy > 0:
        specs.extend(_lin_specs("head_hopfield", NUM_AA_CHANNELS * r_phy, d, True))
        specs.append(TensorSpec("hopfield_gamma", r_phy, raw_shape=(r_phy,)))
    specs.extend(_lin_specs("head_indel_hmm", NUM_INDEL_HMM_CHANNELS, d, True))
    specs.extend(_lin_specs("head_ins_aa", NUM_AA_CHANNELS, d, True))

    specs.append(TensorSpec("pssm_shell_logits", NUM_PHYLO_SHELLS_V4, raw_shape=(NUM_PHYLO_SHELLS_V4,)))
    specs.extend(_lin_specs("pssm_gate_fc1", int(pssm_skip_hidden), PVVEP08_EVO_SKIP_GATE_IN_DIM, True))
    specs.extend(_lin_specs("pssm_gate_fc2", 1, int(pssm_skip_hidden), True))
    specs.append(TensorSpec("ctmc_v", NUM_AA_CHANNELS * NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS, NUM_AA_CHANNELS)))
    specs.append(TensorSpec("ctmc_lambda", NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS,)))
    specs.append(TensorSpec("ctmc_pi", NUM_AA_CHANNELS, raw_shape=(NUM_AA_CHANNELS,)))
    specs.append(TensorSpec("ctmc_gamma_rates", 4, raw_shape=(4,)))
    specs.append(TensorSpec("ctmc_tau", 3, raw_shape=(3,)))

    specs.extend(_lin_specs("clade_gate_fc1", int(clade_skip_hidden), PVVEP08_EVO_SKIP_GATE_IN_DIM, True))
    specs.extend(_lin_specs("clade_gate_fc2", 2, int(clade_skip_hidden), True))
    specs.extend(_lin_specs("boltz_gate_fc1", int(boltz_skip_hidden), PVVEP08_EVO_SKIP_GATE_IN_DIM, True))
    specs.extend(_lin_specs("boltz_gate_fc2", PVVEP08_EVO_BOLTZ_GATE_OUT_DIM, int(boltz_skip_hidden), True))
    if use_gauss_dca_skip:
        specs.extend(_lin_specs("gauss_dca_gate_fc1", int(gauss_dca_skip_hidden), PVVEP08_EVO_SKIP_GATE_IN_DIM, True))
        specs.extend(_lin_specs("gauss_dca_gate_fc2", 1, int(gauss_dca_skip_hidden), True))
    return tuple(specs)


def compute_member_layout(specs: tuple[TensorSpec, ...]) -> tuple[list[int], int]:
    """Returns `(relative_byte_offsets, total_64b_aligned_member_stride)`."""
    offsets: list[int] = []
    cur = 0
    for spec in specs:
        offsets.append(cur)
        cur += align64(spec.numel * 4)
    return offsets, cur


def pack_linear_blis_packed_weights(weight: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Packs `[out_dim, in_dim]` into BLIS `PackedWeights` layout `[N/16, K, 16] + [N%16, K]`."""
    w = np.ascontiguousarray(weight, dtype="<f4")
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    n_panels, n_tail = out_dim // 16, out_dim % 16
    parts: list[npt.NDArray[np.float32]] = []
    if n_panels > 0:
        panels = np.ascontiguousarray(
            w[: n_panels * 16].reshape(n_panels, 16, in_dim).transpose(0, 2, 1), dtype="<f4"
        ).reshape(-1)
        parts.append(panels)
    if n_tail > 0:
        parts.append(np.ascontiguousarray(w[n_panels * 16 :], dtype="<f4").reshape(-1))
    return np.ascontiguousarray(np.concatenate(parts) if len(parts) > 1 else parts[0], dtype="<f4")


def blis_linear_numpy(
    x: npt.NDArray[np.float32],
    packed_w: npt.NDArray[np.float32],
    bias: npt.NDArray[np.float32] | None,
    out_dim: int,
    in_dim: int,
) -> npt.NDArray[np.float32]:
    """FP32 linear projection directly from BLIS `PackedWeights` layout."""
    n_panels, n_tail = out_dim // 16, out_dim % 16
    panel_elems = n_panels * in_dim * 16
    x2d = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, in_dim)
    out = np.empty((x2d.shape[0], out_dim), dtype=np.float32)
    if n_panels > 0:
        w_panels_t = packed_w[:panel_elems].reshape(n_panels, in_dim, 16).transpose(1, 0, 2).reshape(in_dim, n_panels * 16)
        out[:, : n_panels * 16] = x2d @ w_panels_t
    if n_tail > 0:
        tail = packed_w[panel_elems : panel_elems + n_tail * in_dim].reshape(n_tail, in_dim)
        out[:, n_panels * 16 :] = x2d @ tail.T
    if bias is not None:
        out += bias.astype(np.float32)[None, :]
    return out.reshape(*x.shape[:-1], out_dim)


def pack_member_into_payload(
    payload: bytearray,
    sd: dict[str, npt.NDArray[np.float32]],
    specs: tuple[TensorSpec, ...],
    member_stride: int,
    label: str,
) -> None:
    """Packs one member's inference weights in 64B-aligned BLIS layout; rejects non-finite weights fail-closed."""
    member_start = len(payload)
    for spec in specs:
        if spec.name not in sd:
            raise KeyError(f"{label} missing required inference weight {spec.name!r}")
        arr = np.asarray(sd[spec.name], dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{label} weight {spec.name!r} contains non-finite values")
        if spec.packed_linear_shape is not None:
            if arr.shape != spec.packed_linear_shape:
                raise ValueError(f"{label} weight {spec.name!r} shape {arr.shape} != {spec.packed_linear_shape}")
            packed = pack_linear_blis_packed_weights(arr)
        else:
            if arr.shape != spec.raw_shape:
                raise ValueError(f"{label} tensor {spec.name!r} shape {arr.shape} != {spec.raw_shape}")
            packed = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        raw = packed.tobytes()
        padded_len = align64(len(raw))
        payload.extend(raw)
        if padded_len > len(raw):
            payload.extend(b"\x00" * (padded_len - len(raw)))
    if len(payload) - member_start != member_stride:
        raise ValueError(f"{label} internal member stride mismatch during export")


def read_member_view(
    mm: mmap.mmap,
    view: memoryview,
    member_base: int,
    member_stride: int,
    specs: tuple[TensorSpec, ...],
    path_name: str,
    label: str,
) -> PvvepMemberView:
    """Zero-copy reads & validates all 64B-aligned tensors for one member."""
    if (member_base % PVVEP08_ALIGN) != 0:
        raise ValueError(f"{path_name}: {label} unaligned ({member_base})")
    cursor = member_base
    tensors: dict[str, npt.NDArray[np.float32]] = {}
    offsets: dict[str, int] = {}
    for spec in specs:
        if (cursor % PVVEP08_ALIGN) != 0:
            raise ValueError(f"{path_name}: {label} tensor {spec.name} unaligned")
        raw_bytes = spec.numel * 4
        padded_bytes = align64(raw_bytes)
        if cursor + padded_bytes > len(view):
            raise ValueError(f"{path_name}: {label} tensor {spec.name} exceeds file bounds")
        arr: npt.NDArray[np.float32] = np.frombuffer(mm, dtype="<f4", count=spec.numel, offset=cursor)
        if spec.raw_shape:
            arr = arr.reshape(spec.raw_shape)
        arr.flags.writeable = False
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{path_name}: {label} tensor {spec.name!r} non-finite")
        if padded_bytes > raw_bytes:
            with view[cursor + raw_bytes : cursor + padded_bytes] as pad_mv:
                if any(pad_mv):
                    raise ValueError(f"{path_name}: {label} tensor {spec.name!r} non-zero 64B tail padding")
        tensors[spec.name] = arr
        offsets[spec.name] = cursor
        cursor += padded_bytes
    if cursor - member_base != member_stride:
        raise ValueError(f"{path_name}: {label} stride mismatch ({cursor - member_base} != {member_stride})")
    return PvvepMemberView(tensors=tensors, tensor_offsets=offsets)


def prepare_evo_v6_export_state_dict(
    raw_sd: dict[str, npt.NDArray[np.float32]],
    *,
    use_gauss_dca_skip: bool,
    drop_hopfield: bool = False,
) -> dict[str, npt.NDArray[np.float32]]:
    """Converts training `EvoTowerV6` state dict to inference-only `PVVEP08` dict (`fp64`-eigh CTMC)."""
    sd: dict[str, npt.NDArray[np.float32]] = {k: np.asarray(v, dtype=np.float32) for k, v in raw_sd.items()}
    if "j_u" in sd:
        u_raw = sd.pop("j_u").astype(np.float32)
        sd["j_u_dc"] = (u_raw - u_raw.mean(axis=0, keepdims=True)).astype(np.float32)
    if "hopfield_gamma_raw" in sd:
        g_raw = sd.pop("hopfield_gamma_raw").astype(np.float64)
        if drop_hopfield:
            sd["hopfield_gamma"] = np.zeros_like(g_raw, dtype=np.float32)
        else:
            sd["hopfield_gamma"] = np.where(g_raw > 20.0, g_raw, np.log1p(np.exp(g_raw))).astype(np.float32)
    elif drop_hopfield and "hopfield_gamma" in sd:
        sd["hopfield_gamma"] = np.zeros_like(sd["hopfield_gamma"], dtype=np.float32)

    pi_logits = sd.pop("ctmc_pi_logits").astype(np.float64)
    s_raw = sd.pop("ctmc_s_raw_sym").astype(np.float64)
    alpha_raw = float(np.asarray(sd.pop("ctmc_alpha_raw")).reshape(()))
    sd["ctmc_tau"] = sd["ctmc_tau"].astype(np.float32).reshape(3)

    pi_exp = np.exp(pi_logits - np.max(pi_logits))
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
        for k in [k for k in sd if k.startswith("gauss_dca_gate_")]:
            sd.pop(k, None)
    return sd
