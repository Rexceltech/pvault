# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NumPy zero-PyTorch `PVVEP08` wire format, mmap loader, tower inference, and 2-pass Convex LoP fusion.

Strictly zero `torch` imports (`INV-P2B-EVAL-STREAMING-5`): safe for CPU-only streaming evaluation
and multiprocessing workers without loading `libtorch`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import mmap
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .constants import (
    HELIX_BASIS_KCAL_F32,
    MJ_1BODY_R_MINUS_MU_F32,
    MJ_2BODY_J_DC_F32,
    NUM_AA_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    POS_PHI_GLY_BASIS_KCAL_F32,
    PVVEP07_DEFAULT_POTTS_TEMP,
    PVVEP07_DEFAULT_RMS_EPS,
    PVVEP07_DEFAULT_RMS_MIN_SCALE,
    PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP,
    PVVEP07_FLAG_HAS_EVO,
    PVVEP07_FLAG_HAS_STRUCT3D,
    PVVEP07_KNOWN_FLAGS_MASK,
    PVVEP08_DIV_SHELL_WEIGHTS,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_HEADER_BYTES,
    PVVEP08_HEADER_RESERVED_BYTES,
    PVVEP08_MAGIC,
    PVVEP08_MAX_INFO_GAIN_NATS,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN,
    PVVEP08_V81_NEFF_RAMP_K,
    PVVEP08_VERSION,
    S3D_V4_CB_CUTOFF_SQ,
    S3D_V4_SIN_15_DEG,
    SHEET_BASIS_KCAL_F32,
    Pvvep08FusionMode,
    crc32c,
)
from .indel_math import (
    _numpy_tower_cond_and_single_de,
    compute_pvvep08_tower_cond_w_numpy,
)

PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA: float = 1.0
_LN_20_F64: float = math.log(float(NUM_AA_CHANNELS))


def _softplus_np_f32(raw: np.ndarray) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(x))).astype(np.float32)


# ============================================================================
# 1. PVVEP08 512 B Zero-OOF Wire Format (Bit-Exact Parity with Rust `pvvep08_format.rs`)
# ============================================================================

# Prefix [0..104): 8s 2I 6Q 2I 32s = 104 B
# S3D    [104..184): 16I 4f = 80 B
# Evo    [184..288): 18I 8f = 104 B
# Fusion [288..324): 3I 2B 2s 5f = 36 B
# InfoG  [324..332): 2f = 8 B (v8.1 prior nats; +0.0 for v8.0 modes 0/1)
# Tail   [332..512): 180s = 180 B
_PVVEP08_HEADER_STRUCT = struct.Struct("<8s2I6Q2I32s16I4f18I8f3I2B2s5f2f180s")
assert _PVVEP08_HEADER_STRUCT.size == PVVEP08_HEADER_BYTES


def _f32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _validate_pvvep08_fusion_and_info_gain(
    fusion_mode: int, s3d_info_gain_nats: float, evo_info_gain_nats: float
) -> None:
    fm = int(fusion_mode)
    if fm not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported PVVEP08 fusion_mode: {fusion_mode}")
    s3d_ig_bits, evo_ig_bits = _f32_bits(s3d_info_gain_nats), _f32_bits(evo_info_gain_nats)
    both_pos_zero = s3d_ig_bits == 0 and evo_ig_bits == 0
    if fm in (0, 1):
        if not both_pos_zero:
            raise ValueError(f"PVVEP08 fusion_mode {fm} requires +0.0 info_gain priors")
    elif not both_pos_zero:
        s3d_ig_f32, evo_ig_f32 = float(np.float32(s3d_info_gain_nats)), float(np.float32(evo_info_gain_nats))
        if not (
            math.isfinite(s3d_ig_f32)
            and math.isfinite(evo_ig_f32)
            and 0.0 < s3d_ig_f32 <= PVVEP08_MAX_INFO_GAIN_NATS
            and 0.0 < evo_ig_f32 <= PVVEP08_MAX_INFO_GAIN_NATS
        ):
            raise ValueError(f"PVVEP08 fusion_mode={fm} info_gain priors out of (0.0, ln(20)]")


def compute_pvvep08_header_crc32c(header_bytes: bytes) -> int:
    """508-byte CRC-32C over `header[0..68] || header[72..512]` matching Rust `compute_pvvep08_header_crc32c`."""
    if len(header_bytes) != PVVEP08_HEADER_BYTES:
        raise ValueError(f"Expected {PVVEP08_HEADER_BYTES} header bytes, got {len(header_bytes)}")
    return crc32c(header_bytes[:68] + header_bytes[72:])


@dataclass(frozen=True)
class Pvvep08Header:
    """Typed `PVVEP08` 512-byte zero-OOF wire header matching Rust `RawPvvep08Header` byte-for-byte."""

    magic: bytes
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
    # Struct3dTowerV4 [104..184)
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
    # EvoTowerV6 [184..288)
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
    # Zero-OOF Fusion & Indel [288..324)
    ensemble_combine_mode: int
    weight_dtype: int
    indel_reg_half_win: int
    fusion_mode: int
    evo_use_blosum_pca4_edge: int
    rms_eps: float
    rms_min_scale: float
    fusion_indel_phys3d_alpha: float
    s3d_potts_temp: float
    evo_potts_temp: float
    indel_phys_mode: int = 0
    s3d_info_gain_nats: float = 0.0
    evo_info_gain_nats: float = 0.0

    @property
    def has_struct3d(self) -> bool:
        return (self.flags & PVVEP07_FLAG_HAS_STRUCT3D) != 0

    @property
    def has_evo(self) -> bool:
        return (self.flags & PVVEP07_FLAG_HAS_EVO) != 0

    @property
    def evo_use_gauss_dca_skip(self) -> bool:
        return (self.flags & PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP) != 0

    @property
    def evo_blosum_pca4_enabled(self) -> bool:
        return int(self.evo_use_blosum_pca4_edge) != 0

    def pack(self) -> bytes:
        _validate_pvvep08_fusion_and_info_gain(
            int(self.fusion_mode), float(self.s3d_info_gain_nats), float(self.evo_info_gain_nats)
        )
        raw_zero = _PVVEP08_HEADER_STRUCT.pack(
            self.magic,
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
            float(self.s3d_rbf_d_min),
            float(self.s3d_rbf_d_max),
            float(self.s3d_partner_cutoff_angstrom),
            float(self.s3d_ln_eps),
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
            float(self.evo_ln_eps),
            float(self.evo_pssm_skip_eps),
            float(self.evo_pssm_skip_max_scale),
            float(self.evo_clade_skip_max_scale),
            float(self.evo_boltz_skip_max_scale),
            float(self.evo_gauss_dca_skip_max_scale),
            float(self.evo_ctmc_k),
            float(self.evo_js_shrink_k),
            self.ensemble_combine_mode,
            self.weight_dtype,
            self.indel_reg_half_win,
            int(self.fusion_mode),
            int(self.evo_use_blosum_pca4_edge),
            bytes((int(self.indel_phys_mode), 0)),
            float(self.rms_eps),
            float(self.rms_min_scale),
            float(self.fusion_indel_phys3d_alpha),
            float(self.s3d_potts_temp),
            float(self.evo_potts_temp),
            float(self.s3d_info_gain_nats),
            float(self.evo_info_gain_nats),
            b"\x00" * PVVEP08_HEADER_RESERVED_BYTES,
        )
        hcrc = compute_pvvep08_header_crc32c(raw_zero)
        return raw_zero[:68] + struct.pack("<I", hcrc) + raw_zero[72:]

    @classmethod
    def unpack_checked(cls, data: bytes | memoryview) -> Pvvep08Header:
        if len(data) < PVVEP08_HEADER_BYTES:
            raise ValueError(f"PVVEP08 buffer too short: {len(data)} < {PVVEP08_HEADER_BYTES}")
        hb = bytes(data[:PVVEP08_HEADER_BYTES])
        vals = _PVVEP08_HEADER_STRUCT.unpack(hb)
        if vals[0] != PVVEP08_MAGIC:
            raise ValueError(f"Invalid PVVEP08 magic: {vals[0]!r}")
        if vals[1] != PVVEP08_VERSION:
            raise ValueError(f"Unsupported PVVEP08 version: {vals[1]}")
        if (vals[2] & ~PVVEP07_KNOWN_FLAGS_MASK) != 0:
            raise ValueError(f"Unknown PVVEP08 header flags: 0x{vals[2]:x}")
        actual_hcrc = compute_pvvep08_header_crc32c(hb)
        if actual_hcrc != vals[10]:
            raise ValueError(f"PVVEP08 header CRC32C mismatch: stored=0x{vals[10]:08x}, actual=0x{actual_hcrc:08x}")
        config_pad = vals[63]
        if config_pad[0] not in (0, 1) or config_pad[1] != 0 or any(b != 0 for b in vals[71]):
            raise ValueError("Invalid config_pad or non-zero reserved tail bytes in PVVEP08 header")
        _validate_pvvep08_fusion_and_info_gain(vals[61], vals[69], vals[70])
        if vals[62] not in (0, 1):
            raise ValueError(f"Unsupported PVVEP08 evo_use_blosum_pca4_edge: {vals[62]}")
        return cls(
            magic=vals[0],
            version=vals[1],
            flags=vals[2],
            payload_offset=vals[3],
            payload_bytes=vals[4],
            s3d_payload_offset=vals[5],
            s3d_member_stride_bytes=vals[6],
            evo_payload_offset=vals[7],
            evo_member_stride_bytes=vals[8],
            payload_crc32c=vals[9],
            header_crc32c=vals[10],
            payload_sha256=vals[11],
            num_members_3d=vals[12],
            s3d_hidden_dim=vals[13],
            s3d_msg_dim=vals[14],
            s3d_ffn_dim=vals[15],
            s3d_j_head_hidden=vals[16],
            s3d_global_ctx_bottleneck=vals[17],
            s3d_num_layers=vals[18],
            s3d_k_neighbors=vals[19],
            s3d_partner_k_neighbors=vals[20],
            s3d_max_partner_nodes=vals[21],
            s3d_num_rbf=vals[22],
            s3d_max_rel_pos=vals[23],
            s3d_node_in_dim=vals[24],
            s3d_edge_in_dim=vals[25],
            s3d_num_indel_hmm_channels=vals[26],
            s3d_aux_exported=vals[27],
            s3d_rbf_d_min=vals[28],
            s3d_rbf_d_max=vals[29],
            s3d_partner_cutoff_angstrom=vals[30],
            s3d_ln_eps=vals[31],
            num_members_evo=vals[32],
            evo_hidden_dim=vals[33],
            evo_msg_dim=vals[34],
            evo_ffn_dim=vals[35],
            evo_j_head_hidden=vals[36],
            evo_global_ctx_bottleneck=vals[37],
            evo_num_layers=vals[38],
            evo_k_neighbors=vals[39],
            evo_node_in_dim=vals[40],
            evo_edge_in_dim=vals[41],
            evo_max_rel_pos=vals[42],
            evo_j_low_rank=vals[43],
            evo_hopfield_rank=vals[44],
            evo_pssm_skip_hidden=vals[45],
            evo_clade_skip_hidden=vals[46],
            evo_boltz_skip_hidden=vals[47],
            evo_gauss_dca_skip_hidden=vals[48],
            evo_aux_exported=vals[49],
            evo_ln_eps=vals[50],
            evo_pssm_skip_eps=vals[51],
            evo_pssm_skip_max_scale=vals[52],
            evo_clade_skip_max_scale=vals[53],
            evo_boltz_skip_max_scale=vals[54],
            evo_gauss_dca_skip_max_scale=vals[55],
            evo_ctmc_k=vals[56],
            evo_js_shrink_k=vals[57],
            ensemble_combine_mode=vals[58],
            weight_dtype=vals[59],
            indel_reg_half_win=vals[60],
            fusion_mode=vals[61],
            evo_use_blosum_pca4_edge=vals[62],
            rms_eps=vals[64],
            rms_min_scale=vals[65],
            fusion_indel_phys3d_alpha=vals[66],
            s3d_potts_temp=vals[67],
            evo_potts_temp=vals[68],
            indel_phys_mode=int(config_pad[0]),
            s3d_info_gain_nats=vals[69],
            evo_info_gain_nats=vals[70],
        )


class MmapPvvep08Model:
    """Zero-copy memory-mapped `PVVEP08` dual-tower model loader (zero PyTorch required)."""

    def _load_and_validate_members(self, mm: mmap.mmap, view: memoryview) -> None:
        from .export_pvvep import (
            _read_member_view,
            _tensor_specs_for_pvvep02_struct3d,
            _tensor_specs_for_pvvep07_evo,
            compute_member_layout,
        )

        self.header = Pvvep08Header.unpack_checked(view)
        hdr = self.header
        expected_size = hdr.payload_offset + hdr.payload_bytes
        if len(mm) != expected_size:
            raise ValueError(f"PVVEP08 size mismatch: actual={len(mm)}, expected={expected_size}")
        payload_mv = view[hdr.payload_offset : expected_size]
        try:
            actual_crc = crc32c(payload_mv)
            if actual_crc != hdr.payload_crc32c:
                raise ValueError("PVVEP08 payload CRC32C mismatch")
            if hashlib.sha256(payload_mv).digest() != hdr.payload_sha256:
                raise ValueError("PVVEP08 payload SHA-256 mismatch")
        finally:
            payload_mv.release()

        if hdr.has_struct3d:
            s3d_specs = _tensor_specs_for_pvvep02_struct3d(
                hidden_dim=hdr.s3d_hidden_dim,
                msg_dim=hdr.s3d_msg_dim,
                ffn_dim=hdr.s3d_ffn_dim,
                j_head_hidden=hdr.s3d_j_head_hidden,
                global_ctx_bottleneck=hdr.s3d_global_ctx_bottleneck,
                num_layers=hdr.s3d_num_layers,
                node_in_dim=hdr.s3d_node_in_dim,
                edge_in_dim=hdr.s3d_edge_in_dim,
                include_indel_hb_weights=True,
                include_phys_skip_weights=True,
            )
            _, stride = compute_member_layout(s3d_specs)
            if stride != hdr.s3d_member_stride_bytes:
                raise ValueError(f"PVVEP08 s3d stride mismatch: {stride} != {hdr.s3d_member_stride_bytes}")
            for m in range(hdr.num_members_3d):
                base = hdr.s3d_payload_offset + m * stride
                mv = _read_member_view(
                    mm,
                    view,
                    base,
                    stride,
                    s3d_specs,
                    self.path.name,
                    f"struct3d member {m}",
                )
                if bool(np.any(mv.tensors["indel_hb_weights"] < 0.0)):
                    raise ValueError(f"{self.path}: struct3d member {m} has negative indel_hb_weights")
                pw = mv.tensors["s3d_phys_skip_weights"]
                if bool(np.any(pw[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN] < 0.0)):
                    raise ValueError(f"{self.path}: struct3d member {m} has negative s3d_phys_skip_weights")
                if bool(np.any(pw[PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN:] != 0.0)):
                    raise ValueError(f"{self.path}: struct3d member {m} has non-zero s3d_phys_skip_weights padding")
                self.s3d_members.append(mv)

        if hdr.has_evo:
            evo_specs = _tensor_specs_for_pvvep07_evo(
                hidden_dim=hdr.evo_hidden_dim,
                msg_dim=hdr.evo_msg_dim,
                ffn_dim=hdr.evo_ffn_dim,
                j_head_hidden=hdr.evo_j_head_hidden,
                global_ctx_bottleneck=hdr.evo_global_ctx_bottleneck,
                num_layers=hdr.evo_num_layers,
                node_in_dim=hdr.evo_node_in_dim,
                edge_in_dim=hdr.evo_edge_in_dim,
                j_low_rank=hdr.evo_j_low_rank,
                hopfield_rank=hdr.evo_hopfield_rank,
                pssm_skip_hidden=hdr.evo_pssm_skip_hidden,
                clade_skip_hidden=hdr.evo_clade_skip_hidden,
                boltz_skip_hidden=hdr.evo_boltz_skip_hidden,
                boltz_gate_out_dim=PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
                use_gauss_dca_skip=hdr.evo_use_gauss_dca_skip,
                gauss_dca_skip_hidden=hdr.evo_gauss_dca_skip_hidden,
            )
            _, stride = compute_member_layout(evo_specs)
            if stride != hdr.evo_member_stride_bytes:
                raise ValueError(f"PVVEP08 evo stride mismatch: {stride} != {hdr.evo_member_stride_bytes}")
            for m in range(hdr.num_members_evo):
                base = hdr.evo_payload_offset + m * stride
                mv = _read_member_view(
                    mm,
                    view,
                    base,
                    stride,
                    evo_specs,
                    self.path.name,
                    f"evo member {m}",
                )
                self.evo_members.append(mv)

    def __init__(self, path: str | Path) -> None:
        from .export_pvvep import PvvepMemberView

        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self.s3d_members: list[PvvepMemberView] = []
        self.evo_members: list[PvvepMemberView] = []
        try:
            mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
            self._mm = mm
            view = memoryview(mm)
            try:
                self._load_and_validate_members(mm, view)
            finally:
                view.release()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.s3d_members = []
        self.evo_members = []
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None

    def __enter__(self) -> MmapPvvep08Model:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ============================================================================
# 2. Pure-NumPy Struct3dTowerV4 & EvoTowerV6 Inference
# ============================================================================


def _compute_s3d_v4_phys_skip_numpy(
    *,
    base_node_feat: np.ndarray,  # [N_tot, 71]
    torsions_q: np.ndarray,  # [L_q, 9]
    coord_n_ca_c_o: np.ndarray,  # [N_tot, 4, 3]
    coord_mask: np.ndarray,  # [N_tot]
    query_len: int,
    nbr_idx: np.ndarray,  # [L_q, K_tot]
    edge_mask: np.ndarray,  # [L_q, K_tot]
    has_3d_edge: np.ndarray,  # [L_q, K_tot]
    rev_edge_slot: np.ndarray,  # [L_q, K_tot]
    same_chain: np.ndarray,  # [L_q, K_tot]
    k_q: int,
    phys_w: np.ndarray,  # [5+] float32
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact mirror of `Struct3dTowerV4` WT-free MJ Table 3 + DSSP/Pos-Phi-Gly skips."""
    cmask_q = np.asarray(coord_mask[:query_len], dtype=np.bool_)
    coords = np.asarray(coord_n_ca_c_o[:query_len], dtype=np.float32)
    n_xyz = coords[:, 0, :]
    ca_xyz = coords[:, 1, :]
    c_xyz = coords[:, 2, :]
    b_vec = ca_xyz - n_xyz
    c_vec = c_xyz - ca_xyz
    a_vec = np.cross(b_vec, c_vec)
    cb_q = (
        np.float32(-0.5827343) * a_vec
        + np.float32(0.5680283) * b_vec
        - np.float32(0.5406747) * c_vec
        + ca_xyz
    ).astype(np.float32)
    valid_3d_q = cmask_q & np.all(np.isfinite(cb_q), axis=-1)

    nbr_q = np.asarray(nbr_idx[:, :k_q], dtype=np.int64)
    em_q = (
        np.asarray(edge_mask[:, :k_q], dtype=np.bool_)
        & (np.asarray(same_chain[:, :k_q], dtype=np.float32) > 0.5)
        & (nbr_q < query_len)
    )
    rev_q = np.where(em_q, np.asarray(rev_edge_slot[:, :k_q], dtype=np.int64), -1)
    h3d_q = np.asarray(has_3d_edge[:, :k_q], dtype=np.bool_)

    a_ij = np.zeros((query_len, k_q), dtype=np.float32)
    for i in range(query_len):
        if not valid_3d_q[i]:
            continue
        for s in range(k_q):
            if not em_q[i, s] or not h3d_q[i, s]:
                continue
            r = int(rev_q[i, s])
            j = int(nbr_q[i, s])
            if r < 0 or r >= k_q or j < 0 or j >= query_len or abs(i - j) < 2:
                continue
            if not valid_3d_q[j] or not h3d_q[j, r]:
                continue
            d = cb_q[i] - cb_q[j]
            if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= S3D_V4_CB_CUTOFF_SQ:
                a_ij[i, s] = 1.0

    deg_8a = a_ij.sum(axis=-1)
    base_q = np.asarray(base_node_feat[:query_len], dtype=np.float32)
    tor_q = np.asarray(torsions_q[:query_len], dtype=np.float32)
    is_helix = ((base_q[:, 1] > 0.5) & cmask_q).astype(np.float32)
    is_sheet = ((base_q[:, 2] > 0.5) & cmask_q).astype(np.float32)
    is_pos_phi = ((tor_q[:, 6] > 0.5) & (tor_q[:, 0] > S3D_V4_SIN_15_DEG) & cmask_q).astype(np.float32)

    lam = np.asarray(phys_w[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN], dtype=np.float32)
    h_phys = (
        (lam[0] * deg_8a)[:, None] * MJ_1BODY_R_MINUS_MU_F32[None, :]
        + (lam[2] * is_helix)[:, None] * HELIX_BASIS_KCAL_F32[None, :]
        + (lam[3] * is_sheet)[:, None] * SHEET_BASIS_KCAL_F32[None, :]
        + (lam[4] * is_pos_phi)[:, None] * POS_PHI_GLY_BASIS_KCAL_F32[None, :]
    ).astype(np.float32)
    j_phys = (lam[1] * a_ij)[:, :, None, None] * MJ_2BODY_J_DC_F32[None, None, :, :]
    return h_phys, j_phys.astype(np.float32)


def numpy_infer_pvvep08_struct3d(
    model: MmapPvvep08Model,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch `PVVEP08` `Struct3dTowerV4` inference -> `(h_i, J_ij, indel_hmm, ins_aa)`."""
    from .export_pvvep import _infer_single_pvvep02_struct3d_member_numpy, compute_struct3d_v2_geom_numpy

    hdr = model.header
    if not hdr.has_struct3d:
        raise ValueError("PVVEP08 binary does not contain a Struct3dTowerV4 tower")
    bnf = np.asarray(base_node_feat, dtype=np.float32)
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
    n_m = len(model.s3d_members)
    h_acc = None
    j_acc = None
    hmm_acc = None
    ins_acc = None
    inv_m = 1.0 / float(n_m)
    for member in model.s3d_members:
        hm, jm, hmmm, insm = _infer_single_pvvep02_struct3d_member_numpy(
            member,  # type: ignore[arg-type]
            hdr,  # type: ignore[arg-type]
            node_in=node_in,
            edge_in=edge_in,
            query_len=query_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
        )
        h_phys, j_phys = _compute_s3d_v4_phys_skip_numpy(
            base_node_feat=bnf,
            torsions_q=torsions[:query_len],
            coord_n_ca_c_o=coord_n_ca_c_o,
            coord_mask=coord_mask,
            query_len=query_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            has_3d_edge=has_3d_edge,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
            k_q=hdr.s3d_k_neighbors,
            phys_w=member.tensors["s3d_phys_skip_weights"],
        )
        hm = (hm + h_phys).astype(np.float32)
        jm = (jm + j_phys).astype(np.float32)
        if h_acc is None:
            h_acc = hm.astype(np.float64) * inv_m
            j_acc = jm.astype(np.float64) * inv_m
            hmm_acc = hmmm.astype(np.float64) * inv_m
            ins_acc = insm.astype(np.float64) * inv_m
        else:
            assert j_acc is not None and hmm_acc is not None and ins_acc is not None
            h_acc += hm.astype(np.float64) * inv_m
            j_acc += jm.astype(np.float64) * inv_m
            hmm_acc += hmmm.astype(np.float64) * inv_m
            ins_acc += insm.astype(np.float64) * inv_m
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return (
        h_acc.astype(np.float32),
        j_acc.astype(np.float32),
        hmm_acc.astype(np.float32),
        ins_acc.astype(np.float32),
    )


def numpy_infer_pvvep08_evo(
    model: MmapPvvep08Model,
    *,
    node_feat: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    rev_edge_slot: np.ndarray,
    apc_mi_val: np.ndarray,
    gauss_dca_frob: np.ndarray,
    is_local_seq: np.ndarray,
    gauss_dca_edge_stats: np.ndarray | None = None,
    blosum_pca4_edge: np.ndarray | None = None,
    gdca_u: np.ndarray | None = None,
    gdca_v: np.ndarray | None = None,
    gdca_k_fwd: np.ndarray | None = None,
    gdca_k_rev: np.ndarray | None = None,
    gdca_j: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch `PVVEP08` `EvoTowerV6` inference -> `(h_i, J_ij, hop_w, hop_gamma_eff, indel_hmm, ins_aa)`."""
    from .export_pvvep import _infer_single_pvvep07_evo_member_numpy

    hdr = model.header
    if not hdr.has_evo:
        raise ValueError("PVVEP08 binary does not contain an EvoTowerV6 tower")
    n_m = len(model.evo_members)
    if n_m == 1:
        return _infer_single_pvvep07_evo_member_numpy(
            model.evo_members[0],
            hdr,  # type: ignore[arg-type]
            node_feat=node_feat,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            blosum_pca4_edge=blosum_pca4_edge,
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
        hm, jm, hw, hg, hmmm, insm = _infer_single_pvvep07_evo_member_numpy(
            member,
            hdr,  # type: ignore[arg-type]
            node_feat=node_feat,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            blosum_pca4_edge=blosum_pca4_edge,
            gdca_u=gdca_u,
            gdca_v=gdca_v,
            gdca_k_fwd=gdca_k_fwd,
            gdca_k_rev=gdca_k_rev,
            gdca_j=gdca_j,
        )
        hop_w_list.append(hw)
        hop_g_list.append((hg.astype(np.float64) * inv_m).astype(np.float32))
        if h_acc is None:
            h_acc = hm.astype(np.float64) * inv_m
            j_acc = jm.astype(np.float64) * inv_m
            hmm_acc = hmmm.astype(np.float64) * inv_m
            ins_acc = insm.astype(np.float64) * inv_m
        else:
            assert j_acc is not None and hmm_acc is not None and ins_acc is not None
            h_acc += hm.astype(np.float64) * inv_m
            j_acc += jm.astype(np.float64) * inv_m
            hmm_acc += hmmm.astype(np.float64) * inv_m
            ins_acc += insm.astype(np.float64) * inv_m
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return (
        h_acc.astype(np.float32),
        j_acc.astype(np.float32),
        np.concatenate(hop_w_list, axis=-1).astype(np.float32),
        np.concatenate(hop_g_list, axis=0).astype(np.float32),
        hmm_acc.astype(np.float32),
        ins_acc.astype(np.float32),
    )


# ============================================================================
# 3. 2-Pass 0-Parameter Analytical Convex LoP Fusion (`D3-eq` & `D4-div-k1`)
# ============================================================================


def compute_shannon_info_gain_site_numpy(cond_row: np.ndarray, temp: float) -> float:
    """Exact fp64 Shannon information gain `I = max(0, ln(20) - H(softmax(cond / T)))`."""
    t_eff = float(temp) if (math.isfinite(float(temp)) and float(temp) > 0.0) else 1.0
    row = np.asarray(cond_row, dtype=np.float64)
    if not bool(np.all(np.isfinite(row))):
        return 0.0
    scaled = row / t_eff
    m = float(np.max(scaled))
    ex = np.exp(scaled - m)
    z = float(np.sum(ex))
    if not (math.isfinite(z) and z > 0.0):
        return 0.0
    p = ex / z
    ent = -float(np.sum(np.where(p > 0.0, p * np.log(np.maximum(p, 1.0e-300)), 0.0)))
    return max(0.0, _LN_20_F64 - ent)


def compute_n_eff_div_numpy(shell_log1p_neff: np.ndarray | list[float] | tuple[float, ...]) -> float:
    """Divergence-weighted `N_eff_div = sum_s d_s * expm1(clamp(shell_log1p_neff[s], 0, 12))`."""
    n_eff_div = 0.0
    for s, d_s in enumerate(PVVEP08_DIV_SHELL_WEIGHTS):
        raw = float(shell_log1p_neff[s]) if s < len(shell_log1p_neff) else 0.0
        clamped = min(max(raw, 0.0), 12.0) if math.isfinite(raw) else (12.0 if raw > 0.0 else 0.0)
        n_eff_div += d_s * math.expm1(clamped)
    return n_eff_div if (math.isfinite(n_eff_div) and n_eff_div > 0.0) else 0.0


def compute_d4_div_k1_laplace_factor_numpy(shell_log1p_neff: np.ndarray | list[float] | tuple[float, ...]) -> float:
    """Canonical Laplace `k = 1` molecular-clock coverage `N_eff_div / (N_eff_div + 1)` with `[0, 12]` clamping."""
    n_eff_div = compute_n_eff_div_numpy(shell_log1p_neff)
    return n_eff_div / (n_eff_div + 1.0) if n_eff_div > 0.0 else 0.0


def compute_convex_lop_weights_site_numpy(c_3d: float, m_evo: float, info_3d: float, info_evo: float) -> tuple[float, float]:
    """Exact mirror of Rust `pvvep08_fusion::compute_convex_lop_weights_site`."""
    c = min(max(float(c_3d), 0.0), 1.0) if math.isfinite(float(c_3d)) else 0.0
    m = min(max(float(m_evo), 0.0), 1.0) if math.isfinite(float(m_evo)) else 0.0
    cap = max(c, m)
    if cap <= 0.0:
        return 0.0, 0.0
    i3 = max(float(info_3d), 0.0) if math.isfinite(float(info_3d)) else 0.0
    ie = max(float(info_evo), 0.0) if math.isfinite(float(info_evo)) else 0.0
    u3 = c * i3
    ue = m * ie
    denom = u3 + ue
    if denom > 0.0:
        return float(np.float32(cap * (u3 / denom))), float(np.float32(cap * (ue / denom)))
    cm_sum = c + m
    if cm_sum > 0.0:
        return float(np.float32(cap * (c / cm_sum))), float(np.float32(cap * (m / cm_sum)))
    return 0.0, 0.0


def _resolve_v82_site_conservation_legacy_numpy(
    seq_len: int,
    *,
    has_msa_col: np.ndarray | None,
    tier_scalars: np.ndarray | None,
) -> np.ndarray:
    """Fail-closed per-site `cons_i in [0, 1]` from `tier_scalars [L, 4]` with `gap_frac < 1.0` guard."""
    if tier_scalars is None:
        raise ValueError("fusion_mode=3 (v82_poe) with evo_out requires explicit tier_scalars of shape (L, 4)")
    ts = np.asarray(tier_scalars, dtype=np.float32)
    if ts.ndim != 2 or ts.shape != (seq_len, 4):
        raise ValueError(f"fusion_mode=3 (v82_poe) requires tier_scalars with shape ({seq_len}, 4), got {ts.shape}")
    cons = np.zeros((seq_len,), dtype=np.float32)
    if has_msa_col is None:
        return cons
    hmc = np.asarray(has_msa_col, dtype=np.bool_)
    for i in range(seq_len):
        if i >= len(hmc) or not bool(hmc[i]):
            continue
        div_rate = float(ts[i, 1])
        gap_frac = float(ts[i, 2])
        if math.isfinite(div_rate) and math.isfinite(gap_frac) and gap_frac < 1.0:
            d_clamped = np.float32(min(max(div_rate, 0.0), 1.0))
            cons[i] = np.float32(min(max(float(np.float32(1.0) - d_clamped), 0.0), 1.0))
    return cons


def _compute_v82_poe_weights_legacy_numpy(
    c3: np.ndarray,
    m_evo: np.ndarray,
    cons: np.ndarray,
    orphan_plddt: list[float | None] | None,
    w_evo_prior: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of Rust `pvvep08_fusion::compute_v82_poe_weights` (`INV-V82-POE-FUSION-1`)."""
    seq_len = int(len(c3))
    alpha_3d = np.zeros((seq_len,), dtype=np.float32)
    beta_evo = np.zeros((seq_len,), dtype=np.float32)
    max_sum = 0.0
    for i in range(seq_len):
        ci_raw, mi_raw = float(c3[i]), float(m_evo[i])
        ci = min(max(ci_raw, 0.0), 1.0) if math.isfinite(ci_raw) else 0.0
        mi = min(max(mi_raw, 0.0), 1.0) if math.isfinite(mi_raw) else 0.0
        max_sum = max(max_sum, ci + w_evo_prior * mi)
    norm = 1.0 / max(max_sum, 1.0)
    for i in range(seq_len):
        ci_raw, mi_raw = float(c3[i]), float(m_evo[i])
        ci = min(max(ci_raw, 0.0), 1.0) if math.isfinite(ci_raw) else 0.0
        mi = min(max(mi_raw, 0.0), 1.0) if math.isfinite(mi_raw) else 0.0
        cons_raw = float(cons[i]) if i < len(cons) else 0.0
        cons_i = min(max(cons_raw, 0.0), 1.0) if math.isfinite(cons_raw) else 0.0
        cons_site = 1.0 - 0.5 * mi * (1.0 - cons_i)
        if mi == 0.0 and orphan_plddt is not None and orphan_plddt[i] is not None:
            c_eff = max(ci, 0.05 * min(max(float(orphan_plddt[i]) / 40.0, 0.1), 1.0))
        else:
            c_eff = ci
        alpha_3d[i] = np.float32(norm * cons_site * c_eff)
        beta_evo[i] = np.float32(norm * cons_site * w_evo_prior * mi)
    return alpha_3d, beta_evo


def numpy_pvvep08_fuse_towers(
    *,
    s3d_out: dict[str, Any] | None,
    evo_out: dict[str, Any] | None,
    wt_aa: np.ndarray,
    c_3d: np.ndarray,
    has_msa_col: np.ndarray | None,
    tier_neff: float,
    shell_log1p_neff: np.ndarray | list[float] | tuple[float, ...] | None = None,
    fusion_mode: int = int(Pvvep08FusionMode.EQUAL_CONVEX_LOP),
    s3d_potts_temp: float = PVVEP07_DEFAULT_POTTS_TEMP,
    evo_potts_temp: float = PVVEP07_DEFAULT_POTTS_TEMP,
    rms_eps: float = PVVEP07_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
    s3d_info_gain_nats: float = 0.0,
    evo_info_gain_nats: float = 0.0,
    coord_valid: np.ndarray | None = None,
    structure_modality: int | None = None,
    plddt: np.ndarray | None = None,
    tier_scalars: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact 2-pass Convex LoP (`D3-eq`/`D4-div-k1`), `v8.1` reliability, or `v8.2` PoE fusion."""
    wt = np.asarray(wt_aa, dtype=np.int64)
    seq_len = int(len(wt))
    is_v81 = int(fusion_mode) == int(Pvvep08FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81)
    is_v82 = int(fusion_mode) == int(Pvvep08FusionMode.ADDITIVE_BAYESIAN_POE_V82)
    is_v81_or_v82 = is_v81 or is_v82
    orphan_plddt: list[float | None] | None = None
    if s3d_out is None:
        c3 = np.zeros((seq_len,), dtype=np.float32)
    elif is_v81_or_v82:
        if coord_valid is None or structure_modality is None:
            raise ValueError("fusion_mode in {2, 3} with s3d_out requires explicit coord_valid and structure_modality")
        mod_i = int(structure_modality)
        if mod_i not in (0, 1, 2):
            raise ValueError(f"Invalid structure_modality: {structure_modality!r} (expected 0=None, 1=Experimental, 2=AlphaFold)")
        cv = np.asarray(coord_valid, dtype=np.bool_)
        c3 = np.zeros((seq_len,), dtype=np.float32)
        orphan_plddt = [None] * seq_len
        if mod_i == 1 or (mod_i == 2 and plddt is None):
            c3 = np.where(cv[:seq_len], np.float32(1.0), np.float32(0.0)).astype(np.float32)
        elif mod_i == 2 and plddt is not None:
            p_arr = np.asarray(plddt, dtype=np.float32)
            for i in range(seq_len):
                if not bool(cv[i]):
                    continue
                raw_p = float(p_arr[i])
                p_clean = float(np.float32(min(max(raw_p, 0.0), 100.0) if math.isfinite(raw_p) else (100.0 if raw_p > 0.0 else 0.0)))
                c3[i] = np.float32(min(max((np.float32(p_clean) - np.float32(40.0)) / np.float32(30.0), np.float32(0.0)), np.float32(1.0)))
                orphan_plddt[i] = p_clean
    else:
        c3 = np.asarray(c_3d, dtype=np.float32)

    v82_cons: np.ndarray | None = None
    if is_v82:
        if evo_out is not None:
            v82_cons = _resolve_v82_site_conservation_legacy_numpy(
                seq_len, has_msa_col=has_msa_col, tier_scalars=tier_scalars
            )
        else:
            v82_cons = np.zeros((seq_len,), dtype=np.float32)

    m_evo = np.zeros((seq_len,), dtype=np.float32)
    if evo_out is not None and has_msa_col is not None:
        hmc = np.asarray(has_msa_col, dtype=np.bool_)
        sh_arr = shell_log1p_neff if shell_log1p_neff is not None else (0.0,) * NUM_PHYLO_SHELLS_V4
        tn_f = float(tier_neff)
        if is_v81_or_v82:
            tn_clean = float(np.float32(tn_f)) if (math.isfinite(tn_f) and tn_f > 0.0) else 0.0
            n_eff_eff = max(tn_clean, compute_n_eff_div_numpy(sh_arr))
            if math.isfinite(n_eff_eff) and n_eff_eff > 0.0:
                prot_factor = np.float32(n_eff_eff / (n_eff_eff + PVVEP08_V81_NEFF_RAMP_K))
                m_evo = np.where(hmc, prot_factor, np.float32(0.0)).astype(np.float32)
        elif math.isfinite(tn_f) and tn_f > 0.0:
            prot_factor = (
                np.float32(1.0)
                if int(fusion_mode) == int(Pvvep08FusionMode.EQUAL_CONVEX_LOP)
                else np.float32(compute_d4_div_k1_laplace_factor_numpy(sh_arr))
            )
            m_evo = np.where(hmc, prot_factor, np.float32(0.0)).astype(np.float32)

    # Pass 1: unweighted conditional logits
    s3d_cond_raw = None
    if s3d_out is not None:
        s3d_cond_raw, _ = _numpy_tower_cond_and_single_de(
            s3d_out["h_i"], s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt
        )
    evo_cond_raw = None
    if evo_out is not None:
        evo_cond_raw, _ = _numpy_tower_cond_and_single_de(
            evo_out["h_i"],
            evo_out["j_ij"],
            evo_out["nbr_idx"],
            evo_out["edge_mask"],
            wt,
            hopfield_w=evo_out.get("hopfield_w"),
            hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
        )

    t3 = float(s3d_potts_temp) if (math.isfinite(float(s3d_potts_temp)) and float(s3d_potts_temp) > 0.0) else 1.0
    te = float(evo_potts_temp) if (math.isfinite(float(evo_potts_temp)) and float(evo_potts_temp) > 0.0) else 1.0

    w_evo_prior = (
        float(np.float32(evo_info_gain_nats)) / float(np.float32(s3d_info_gain_nats))
        if (math.isfinite(s3d_info_gain_nats) and math.isfinite(evo_info_gain_nats) and s3d_info_gain_nats > 0.0 and evo_info_gain_nats > 0.0)
        else 1.0
    )
    if is_v82:
        assert v82_cons is not None
        alpha_3d, beta_evo = _compute_v82_poe_weights_legacy_numpy(c3, m_evo, v82_cons, orphan_plddt, w_evo_prior)
    else:
        alpha_3d = np.zeros((seq_len,), dtype=np.float32)
        beta_evo = np.zeros((seq_len,), dtype=np.float32)
        for i in range(seq_len):
            ci = float(c3[i])
            mi = float(m_evo[i])
            if is_v81:
                if mi > 0.0:
                    cap = max(ci, mi)
                    num_3d, num_evo = ci, w_evo_prior * mi
                    denom = num_3d + num_evo
                    a_i, b_i = float(np.float32(cap * (num_3d / denom))), float(np.float32(cap * (num_evo / denom)))
                elif orphan_plddt is not None and orphan_plddt[i] is not None:
                    floor_w = 0.05 * min(max(orphan_plddt[i] / 40.0, 0.1), 1.0)
                    a_i, b_i = float(np.float32(max(ci, floor_w))), 0.0
                else:
                    a_i, b_i = (float(np.float32(ci)), 0.0) if ci > 0.0 else (0.0, 0.0)
            elif int(fusion_mode) == int(Pvvep08FusionMode.EQUAL_CONVEX_LOP):
                a_i, b_i = compute_convex_lop_weights_site_numpy(ci, mi, 1.0 if ci > 0.0 else 0.0, 1.0 if mi > 0.0 else 0.0)
            else:
                i3 = compute_shannon_info_gain_site_numpy(s3d_cond_raw[i], t3) if (ci > 0.0 and s3d_cond_raw is not None) else 0.0
                ie = compute_shannon_info_gain_site_numpy(evo_cond_raw[i], te) if (mi > 0.0 and evo_cond_raw is not None) else 0.0
                a_i, b_i = compute_convex_lop_weights_site_numpy(ci, mi, i3, ie)
            alpha_3d[i] = np.float32(a_i)
            beta_evo[i] = np.float32(b_i)

    # Pass 2: exact sqrt(w_i w_j) weighted conditional logits in fp64
    s3d_cond_w = None
    if s3d_out is not None:
        s3d_cond_w = compute_pvvep08_tower_cond_w_numpy(
            s3d_out["h_i"], s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt, alpha_3d
        )
    evo_cond_w = None
    if evo_out is not None:
        evo_cond_w = compute_pvvep08_tower_cond_w_numpy(
            evo_out["h_i"],
            evo_out["j_ij"],
            evo_out["nbr_idx"],
            evo_out["edge_mask"],
            wt,
            beta_evo,
            hopfield_w=evo_out.get("hopfield_w"),
            hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
        )

    cond_fused_nats = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    if s3d_cond_w is not None:
        cond_fused_nats += s3d_cond_w / t3
    if evo_cond_w is not None:
        cond_fused_nats += evo_cond_w / te

    fused_single_de_nats = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    for i in range(seq_len):
        wi = int(wt[i])
        if 0 <= wi < NUM_AA_CHANNELS:
            fused_single_de_nats[i] = cond_fused_nats[i] - cond_fused_nats[i, wi]

    # SSOT sigma_fused_nats(): active alpha+beta for v8.1/v8.2, max(c_3d, m_evo) for v8.0 (0 ULP preserved)
    cov_w = (
        alpha_3d.astype(np.float64) + beta_evo.astype(np.float64)
        if is_v81_or_v82
        else np.maximum(c3.astype(np.float64), m_evo.astype(np.float64))
    )
    centered = cond_fused_nats - cond_fused_nats.mean(axis=-1, keepdims=True)
    row_var = np.mean(centered * centered, axis=-1)
    w_sum = float(np.sum(np.where(cov_w > 0.0, cov_w, 0.0)))
    floor_rms = max(float(rms_min_scale), 1.0e-3)
    if w_sum > 0.0:
        w_var = float(np.sum(np.where(cov_w > 0.0, cov_w * row_var, 0.0))) / w_sum
        sigma_fused_nats = max(math.sqrt(w_var + max(float(rms_eps), 0.0)), floor_rms)
    else:
        sigma_fused_nats = floor_rms

    return {
        "seq_len": seq_len,
        "fusion_mode": int(fusion_mode),
        "c_3d": c3,
        "m_evo": m_evo,
        "alpha_3d": alpha_3d,
        "beta_evo": beta_evo,
        "s3d_potts_temp": t3,
        "evo_potts_temp": te,
        "s3d_cond_raw": s3d_cond_raw,
        "evo_cond_raw": evo_cond_raw,
        "s3d_cond_w": s3d_cond_w,
        "evo_cond_w": evo_cond_w,
        "cond_fused_nats": cond_fused_nats,
        "fused_single_de_nats": fused_single_de_nats,
        "sigma_fused_nats": sigma_fused_nats,
    }
