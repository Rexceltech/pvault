# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` `PVVEP08` 512B wire header, CRC32C/SHA-256 verification, and `MmapPvvep08Model`.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
Enforces full fail-closed parity with Rust `pvvep08_format.rs` and deterministic `memoryview`
release before `mmap.close()` on corrupted inputs (`INV-V8-WIRE-BITEXACT-4`).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from ..constants import (
    NUM_AA_CHANNELS,
    PVVEP08_ALIGN,
    PVVEP08_ENSEMBLE_MEAN_POTTS,
    PVVEP08_EVO_NODE_IN_DIM,
    PVVEP08_FLAG_EVO_USE_GAUSS_DCA_SKIP,
    PVVEP08_FLAG_HAS_EVO,
    PVVEP08_FLAG_HAS_STRUCT3D,
    PVVEP08_HEADER_BYTES,
    PVVEP08_HEADER_RESERVED_BYTES,
    PVVEP08_KNOWN_FLAGS_MASK,
    PVVEP08_MAGIC,
    PVVEP08_MAX_FUSION_INDEL_PHYS3D_ALPHA,
    PVVEP08_MAX_HOPFIELD_RANK,
    PVVEP08_MAX_INFO_GAIN_NATS,
    PVVEP08_MAX_MEMBERS,
    PVVEP08_MAX_POTTS_TEMP,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN,
    PVVEP08_VERSION,
    PVVEP08_WEIGHT_DTYPE_FP32_BLIS,
    FusionMode,
    IndelPhysicsMode,
    crc32c,
)
from .layout import (
    PvvepMemberView,
    compute_member_layout,
    read_member_view,
    tensor_specs_evo_v6,
    tensor_specs_struct3d_v4,
)

# Prefix [0..104): 8s 2I 6Q 2I 32s = 104 B
# S3D    [104..184): 16I 4f = 80 B
# Evo    [184..288): 18I 8f = 104 B
# Fusion [288..324): 3I 2B 2s 5f = 36 B
# InfoG  [324..332): 2f = 8 B (v8.1 prior nats; +0.0 for v8.0 modes 0/1)
# Tail   [332..512): 180s = 180 B
_PVVEP08_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<8s2I6Q2I32s16I4f18I8f3I2B2s5f2f180s")
if _PVVEP08_HEADER_STRUCT.size != PVVEP08_HEADER_BYTES:
    raise AssertionError("PVVEP08 header struct must be exactly 512 bytes")


def _f32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def parse_fusion_mode(raw: int | str | FusionMode) -> FusionMode:
    if isinstance(raw, FusionMode):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw in (0, 1, 2, 3):
            return FusionMode(raw)
        raise ValueError(f"Unsupported PVVEP08 fusion_mode int: {raw}")
    s = str(raw).strip().lower()
    if s in ("0", "d3_eq", "d3-eq", "equal", "equal_convex_lop"):
        return FusionMode.EQUAL_CONVEX_LOP
    if s in ("1", "d4_div_k1", "d4-div-k1", "shannon", "shannon_div_k1_convex_lop"):
        return FusionMode.SHANNON_DIV_K1_CONVEX_LOP
    if s in ("2", "v81_fp", "v81-fp", "v81", "first_principles_reliability_v81"):
        return FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81
    if s in ("3", "v82_poe", "v82-poe", "poe_f1", "poe-f1", "v82", "additive_bayesian_poe_v82"):
        return FusionMode.ADDITIVE_BAYESIAN_POE_V82
    raise ValueError(f"Unsupported PVVEP08 fusion_mode: {raw!r} (expected d3_eq | d4_div_k1 | v81_fp | v82_poe)")


def parse_indel_phys_mode(raw: int | str | IndelPhysicsMode) -> tuple[int, IndelPhysicsMode]:
    """Parses `PVVEP08` wire `config_pad[0]` indel physics mode (`0=c1_v721`, `1=c2_fix_ins_bbvol_anmclos`)."""
    if isinstance(raw, IndelPhysicsMode):
        if raw is IndelPhysicsMode.C1_V721:
            return (0, raw)
        if raw is IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS:
            return (1, raw)
        raise ValueError(f"Unsupported PVVEP08 wire indel_phys_mode: {raw!r} (expected c1_v721 | c2_fix_ins_bbvol_anmclos)")
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw == 0:
            return (0, IndelPhysicsMode.C1_V721)
        if raw == 1:
            return (1, IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS)
        raise ValueError(f"Unsupported PVVEP08 wire indel_phys_mode int: {raw} (expected 0 | 1)")
    s = str(raw).strip().lower()
    if s in ("0", "c1", "c1_v721", "c1-v721"):
        return (0, IndelPhysicsMode.C1_V721)
    if s in ("1", "c2", "c2_fix_ins_bbvol_anmclos", "c2-fix-ins-bbvol-anmclos"):
        return (1, IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS)
    raise ValueError(f"Unsupported PVVEP08 wire indel_phys_mode: {raw!r} (expected c1_v721 | c2_fix_ins_bbvol_anmclos)")


def compute_pvvep08_header_crc32c(header_bytes: bytes) -> int:
    """508-byte CRC-32C over `header[0..68] || header[72..512]` matching Rust `compute_pvvep08_header_crc32c`."""
    if len(header_bytes) != PVVEP08_HEADER_BYTES:
        raise ValueError(f"Expected {PVVEP08_HEADER_BYTES} header bytes, got {len(header_bytes)}")
    return crc32c(header_bytes[:68] + header_bytes[72:])


@dataclass(frozen=True, slots=True)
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
        return (self.flags & PVVEP08_FLAG_HAS_STRUCT3D) != 0

    @property
    def has_evo(self) -> bool:
        return (self.flags & PVVEP08_FLAG_HAS_EVO) != 0

    @property
    def evo_use_gauss_dca_skip(self) -> bool:
        return (self.flags & PVVEP08_FLAG_EVO_USE_GAUSS_DCA_SKIP) != 0

    @property
    def evo_blosum_pca4_enabled(self) -> bool:
        return int(self.evo_use_blosum_pca4_edge) != 0

    @property
    def fusion_mode_enum(self) -> FusionMode:
        return FusionMode(int(self.fusion_mode))

    @property
    def indel_phys_mode_enum(self) -> IndelPhysicsMode:
        return parse_indel_phys_mode(int(self.indel_phys_mode))[1]

    def validate(self) -> None:
        """Full fail-closed validation matching Rust `pvvep08_format.rs`."""
        if self.magic != PVVEP08_MAGIC:
            raise ValueError(f"Invalid PVVEP08 magic: {self.magic!r}")
        if self.version != PVVEP08_VERSION:
            raise ValueError(f"Unsupported PVVEP08 version: {self.version}")
        if (self.flags & ~PVVEP08_KNOWN_FLAGS_MASK) != 0:
            raise ValueError(f"Unknown PVVEP08 flags: 0x{self.flags:x}")
        if self.payload_offset != PVVEP08_HEADER_BYTES or (self.payload_bytes % PVVEP08_ALIGN) != 0:
            raise ValueError(f"Invalid PVVEP08 payload geometry: off={self.payload_offset}, len={self.payload_bytes}")
        if not (self.has_struct3d or self.has_evo):
            raise ValueError("PVVEP08 header must contain at least one tower (struct3d or evo)")
        if self.has_struct3d != (self.num_members_3d > 0) or self.num_members_3d > PVVEP08_MAX_MEMBERS:
            raise ValueError(
                f"Inconsistent PVVEP08 struct3d flags/members: has={self.has_struct3d}, n={self.num_members_3d}"
            )
        if self.has_evo != (self.num_members_evo > 0) or self.num_members_evo > PVVEP08_MAX_MEMBERS:
            raise ValueError(f"Inconsistent PVVEP08 evo flags/members: has={self.has_evo}, n={self.num_members_evo}")
        if (not self.has_evo) and (self.evo_use_gauss_dca_skip or self.evo_blosum_pca4_enabled):
            raise ValueError("PVVEP08 evo feature flags set while has_evo is false")
        if self.s3d_aux_exported != 0 or self.evo_aux_exported != 0:
            raise ValueError(f"PVVEP08 forbids exported aux heads: s3d={self.s3d_aux_exported}, evo={self.evo_aux_exported}")
        if self.ensemble_combine_mode != PVVEP08_ENSEMBLE_MEAN_POTTS:
            raise ValueError(f"Unsupported PVVEP08 ensemble_combine_mode: {self.ensemble_combine_mode}")
        if self.weight_dtype != PVVEP08_WEIGHT_DTYPE_FP32_BLIS:
            raise ValueError(f"Unsupported PVVEP08 weight_dtype: {self.weight_dtype}")
        if self.has_struct3d:
            if self.s3d_payload_offset != PVVEP08_HEADER_BYTES:
                raise ValueError(f"Invalid PVVEP08 s3d_payload_offset: {self.s3d_payload_offset} != {PVVEP08_HEADER_BYTES}")
            if self.s3d_member_stride_bytes == 0 or (self.s3d_member_stride_bytes % PVVEP08_ALIGN) != 0:
                raise ValueError(f"Invalid PVVEP08 s3d_member_stride_bytes: {self.s3d_member_stride_bytes}")
        elif self.s3d_payload_offset != 0 or self.s3d_member_stride_bytes != 0:
            raise ValueError(
                f"PVVEP08 s3d offset/stride must be 0 when has_struct3d is false: "
                f"off={self.s3d_payload_offset}, stride={self.s3d_member_stride_bytes}"
            )
        expected_evo_off = PVVEP08_HEADER_BYTES + self.num_members_3d * self.s3d_member_stride_bytes
        if self.has_evo:
            if self.evo_payload_offset != expected_evo_off:
                raise ValueError(f"Invalid PVVEP08 evo_payload_offset: {self.evo_payload_offset} != {expected_evo_off}")
            if self.evo_member_stride_bytes == 0 or (self.evo_member_stride_bytes % PVVEP08_ALIGN) != 0:
                raise ValueError(f"Invalid PVVEP08 evo_member_stride_bytes: {self.evo_member_stride_bytes}")
        elif self.evo_payload_offset != 0 or self.evo_member_stride_bytes != 0:
            raise ValueError(
                f"PVVEP08 evo offset/stride must be 0 when has_evo is false: "
                f"off={self.evo_payload_offset}, stride={self.evo_member_stride_bytes}"
            )
        expected_payload = (
            self.num_members_3d * self.s3d_member_stride_bytes
            + self.num_members_evo * self.evo_member_stride_bytes
        )
        if self.payload_bytes != expected_payload:
            raise ValueError(f"PVVEP08 payload_bytes mismatch: {self.payload_bytes} != {expected_payload}")
        if self.fusion_mode not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported PVVEP08 fusion_mode: {self.fusion_mode}")
        s3d_ig_bits, evo_ig_bits = _f32_bits(self.s3d_info_gain_nats), _f32_bits(self.evo_info_gain_nats)
        both_pos_zero = s3d_ig_bits == 0 and evo_ig_bits == 0
        if self.fusion_mode in (0, 1):
            if not both_pos_zero:
                raise ValueError(
                    f"PVVEP08 fusion_mode {self.fusion_mode} requires +0.0 info_gain priors, "
                    f"got ({self.s3d_info_gain_nats!r}, {self.evo_info_gain_nats!r})"
                )
        elif not both_pos_zero:
            s3d_ig_f32, evo_ig_f32 = float(np.float32(self.s3d_info_gain_nats)), float(np.float32(self.evo_info_gain_nats))
            if not (
                math.isfinite(s3d_ig_f32)
                and math.isfinite(evo_ig_f32)
                and 0.0 < s3d_ig_f32 <= PVVEP08_MAX_INFO_GAIN_NATS
                and 0.0 < evo_ig_f32 <= PVVEP08_MAX_INFO_GAIN_NATS
            ):
                raise ValueError(
                    f"PVVEP08 fusion_mode={self.fusion_mode} requires info_gain priors both +0.0 or both finite in "
                    f"(0.0, {PVVEP08_MAX_INFO_GAIN_NATS}], got ({self.s3d_info_gain_nats!r}, {self.evo_info_gain_nats!r})"
                )
        if self.evo_use_blosum_pca4_edge not in (0, 1):
            raise ValueError(f"Unsupported PVVEP08 evo_use_blosum_pca4_edge: {self.evo_use_blosum_pca4_edge}")
        if self.indel_phys_mode not in (0, 1):
            raise ValueError(f"Unsupported PVVEP08 indel_phys_mode in config_pad[0]: {self.indel_phys_mode}")
        if not (math.isfinite(self.s3d_potts_temp) and 0.0 < self.s3d_potts_temp <= PVVEP08_MAX_POTTS_TEMP):
            raise ValueError(f"Invalid s3d_potts_temp: {self.s3d_potts_temp}")
        if not (math.isfinite(self.evo_potts_temp) and 0.0 < self.evo_potts_temp <= PVVEP08_MAX_POTTS_TEMP):
            raise ValueError(f"Invalid evo_potts_temp: {self.evo_potts_temp}")
        if not (
            math.isfinite(self.fusion_indel_phys3d_alpha)
            and 0.0 <= self.fusion_indel_phys3d_alpha <= PVVEP08_MAX_FUSION_INDEL_PHYS3D_ALPHA
        ):
            raise ValueError(f"Invalid fusion_indel_phys3d_alpha: {self.fusion_indel_phys3d_alpha}")
        if not (math.isfinite(self.rms_eps) and self.rms_eps > 0.0):
            raise ValueError(f"Invalid rms_eps: {self.rms_eps}")
        if not (math.isfinite(self.rms_min_scale) and self.rms_min_scale > 0.0):
            raise ValueError(f"Invalid rms_min_scale: {self.rms_min_scale}")
        if self.has_struct3d and not (math.isfinite(self.s3d_ln_eps) and self.s3d_ln_eps > 0.0):
            raise ValueError(f"Invalid s3d_ln_eps: {self.s3d_ln_eps}")
        if self.has_evo:
            if not (math.isfinite(self.evo_ln_eps) and self.evo_ln_eps > 0.0):
                raise ValueError(f"Invalid evo_ln_eps: {self.evo_ln_eps}")
            if int(self.evo_node_in_dim) != PVVEP08_EVO_NODE_IN_DIM:
                raise ValueError(f"Invalid PVVEP08 evo_node_in_dim: {self.evo_node_in_dim} != {PVVEP08_EVO_NODE_IN_DIM}")
            if not (1 <= int(self.evo_j_low_rank) <= NUM_AA_CHANNELS):
                raise ValueError(f"Invalid PVVEP08 evo_j_low_rank: {self.evo_j_low_rank}")
            if not (0 <= int(self.evo_hopfield_rank) <= PVVEP08_MAX_HOPFIELD_RANK):
                raise ValueError(f"Invalid PVVEP08 evo_hopfield_rank: {self.evo_hopfield_rank}")
            for sname, sval in (
                ("evo_pssm_skip_max_scale", self.evo_pssm_skip_max_scale),
                ("evo_clade_skip_max_scale", self.evo_clade_skip_max_scale),
                ("evo_boltz_skip_max_scale", self.evo_boltz_skip_max_scale),
            ):
                sf32 = float(np.float32(sval))
                if not (math.isfinite(sf32) and sf32 > 0.0):
                    raise ValueError(f"Invalid PVVEP08 {sname}: {sval}")
            gdca_f32 = float(np.float32(self.evo_gauss_dca_skip_max_scale))
            if self.evo_use_gauss_dca_skip:
                if not (math.isfinite(gdca_f32) and gdca_f32 > 0.0):
                    raise ValueError(f"Invalid PVVEP08 evo_gauss_dca_skip_max_scale: {self.evo_gauss_dca_skip_max_scale}")
            elif gdca_f32 != 0.0 or int(self.evo_gauss_dca_skip_hidden) != 0:
                raise ValueError("PVVEP08 evo_gauss_dca_skip_max_scale/hidden must be 0 when EVO_USE_GAUSS_DCA_SKIP is unset")

    def pack(self) -> bytes:
        self.validate()
        raw_zero = _PVVEP08_HEADER_STRUCT.pack(
            self.magic, self.version, self.flags, self.payload_offset, self.payload_bytes,
            self.s3d_payload_offset, self.s3d_member_stride_bytes,
            self.evo_payload_offset, self.evo_member_stride_bytes,
            self.payload_crc32c, 0, self.payload_sha256,
            self.num_members_3d, self.s3d_hidden_dim, self.s3d_msg_dim, self.s3d_ffn_dim,
            self.s3d_j_head_hidden, self.s3d_global_ctx_bottleneck, self.s3d_num_layers,
            self.s3d_k_neighbors, self.s3d_partner_k_neighbors, self.s3d_max_partner_nodes,
            self.s3d_num_rbf, self.s3d_max_rel_pos, self.s3d_node_in_dim, self.s3d_edge_in_dim,
            self.s3d_num_indel_hmm_channels, self.s3d_aux_exported,
            float(self.s3d_rbf_d_min), float(self.s3d_rbf_d_max),
            float(self.s3d_partner_cutoff_angstrom), float(self.s3d_ln_eps),
            self.num_members_evo, self.evo_hidden_dim, self.evo_msg_dim, self.evo_ffn_dim,
            self.evo_j_head_hidden, self.evo_global_ctx_bottleneck, self.evo_num_layers,
            self.evo_k_neighbors, self.evo_node_in_dim, self.evo_edge_in_dim,
            self.evo_max_rel_pos, self.evo_j_low_rank, self.evo_hopfield_rank,
            self.evo_pssm_skip_hidden, self.evo_clade_skip_hidden, self.evo_boltz_skip_hidden,
            self.evo_gauss_dca_skip_hidden, self.evo_aux_exported,
            float(self.evo_ln_eps), float(self.evo_pssm_skip_eps), float(self.evo_pssm_skip_max_scale),
            float(self.evo_clade_skip_max_scale), float(self.evo_boltz_skip_max_scale),
            float(self.evo_gauss_dca_skip_max_scale), float(self.evo_ctmc_k), float(self.evo_js_shrink_k),
            self.ensemble_combine_mode, self.weight_dtype, self.indel_reg_half_win,
            int(self.fusion_mode), int(self.evo_use_blosum_pca4_edge), bytes((int(self.indel_phys_mode), 0)),
            float(self.rms_eps), float(self.rms_min_scale), float(self.fusion_indel_phys3d_alpha),
            float(self.s3d_potts_temp), float(self.evo_potts_temp),
            float(self.s3d_info_gain_nats), float(self.evo_info_gain_nats),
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
        actual_hcrc = compute_pvvep08_header_crc32c(hb)
        if actual_hcrc != vals[10]:
            raise ValueError(f"PVVEP08 header CRC32C mismatch: stored=0x{vals[10]:08x}, actual=0x{actual_hcrc:08x}")
        config_pad = vals[63]
        if config_pad[0] not in (0, 1) or config_pad[1] != 0 or any(b != 0 for b in vals[71]):
            raise ValueError("Invalid config_pad[0] (>1) or non-zero config_pad[1]/reserved tail bytes in PVVEP08 header")
        hdr = cls(
            magic=vals[0], version=vals[1], flags=vals[2], payload_offset=vals[3], payload_bytes=vals[4],
            s3d_payload_offset=vals[5], s3d_member_stride_bytes=vals[6],
            evo_payload_offset=vals[7], evo_member_stride_bytes=vals[8],
            payload_crc32c=vals[9], header_crc32c=vals[10], payload_sha256=vals[11],
            num_members_3d=vals[12], s3d_hidden_dim=vals[13], s3d_msg_dim=vals[14], s3d_ffn_dim=vals[15],
            s3d_j_head_hidden=vals[16], s3d_global_ctx_bottleneck=vals[17], s3d_num_layers=vals[18],
            s3d_k_neighbors=vals[19], s3d_partner_k_neighbors=vals[20], s3d_max_partner_nodes=vals[21],
            s3d_num_rbf=vals[22], s3d_max_rel_pos=vals[23], s3d_node_in_dim=vals[24], s3d_edge_in_dim=vals[25],
            s3d_num_indel_hmm_channels=vals[26], s3d_aux_exported=vals[27],
            s3d_rbf_d_min=vals[28], s3d_rbf_d_max=vals[29], s3d_partner_cutoff_angstrom=vals[30], s3d_ln_eps=vals[31],
            num_members_evo=vals[32], evo_hidden_dim=vals[33], evo_msg_dim=vals[34], evo_ffn_dim=vals[35],
            evo_j_head_hidden=vals[36], evo_global_ctx_bottleneck=vals[37], evo_num_layers=vals[38],
            evo_k_neighbors=vals[39], evo_node_in_dim=vals[40], evo_edge_in_dim=vals[41],
            evo_max_rel_pos=vals[42], evo_j_low_rank=vals[43], evo_hopfield_rank=vals[44],
            evo_pssm_skip_hidden=vals[45], evo_clade_skip_hidden=vals[46], evo_boltz_skip_hidden=vals[47],
            evo_gauss_dca_skip_hidden=vals[48], evo_aux_exported=vals[49],
            evo_ln_eps=vals[50], evo_pssm_skip_eps=vals[51], evo_pssm_skip_max_scale=vals[52],
            evo_clade_skip_max_scale=vals[53], evo_boltz_skip_max_scale=vals[54],
            evo_gauss_dca_skip_max_scale=vals[55], evo_ctmc_k=vals[56], evo_js_shrink_k=vals[57],
            ensemble_combine_mode=vals[58], weight_dtype=vals[59], indel_reg_half_win=vals[60],
            fusion_mode=vals[61], evo_use_blosum_pca4_edge=vals[62],
            rms_eps=vals[64], rms_min_scale=vals[65], fusion_indel_phys3d_alpha=vals[66],
            s3d_potts_temp=vals[67], evo_potts_temp=vals[68], indel_phys_mode=int(config_pad[0]),
            s3d_info_gain_nats=vals[69], evo_info_gain_nats=vals[70],
        )
        hdr.validate()
        return hdr


class MmapPvvep08Model:
    """Zero-copy memory-mapped `PVVEP08` dual-tower model loader (strictly zero `torch`)."""

    def __init__(self, path: str | Path) -> None:
        self.path: Path = Path(path)
        self._fp: io.BufferedReader | None = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self.header: Pvvep08Header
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

    def _load_and_validate_members(self, mm: mmap.mmap, view: memoryview) -> None:
        hdr = Pvvep08Header.unpack_checked(view)
        self.header = hdr
        expected_size = hdr.payload_offset + hdr.payload_bytes
        if len(mm) != expected_size:
            raise ValueError(f"PVVEP08 size mismatch: actual={len(mm)}, expected={expected_size}")
        payload_mv = view[hdr.payload_offset : expected_size]
        try:
            if crc32c(payload_mv) != hdr.payload_crc32c:
                raise ValueError("PVVEP08 payload CRC32C mismatch")
            if hashlib.sha256(payload_mv).digest() != hdr.payload_sha256:
                raise ValueError("PVVEP08 payload SHA-256 mismatch")
        finally:
            payload_mv.release()

        if hdr.has_struct3d:
            s3d_specs = tensor_specs_struct3d_v4(
                hidden_dim=hdr.s3d_hidden_dim, msg_dim=hdr.s3d_msg_dim, ffn_dim=hdr.s3d_ffn_dim,
                j_head_hidden=hdr.s3d_j_head_hidden, global_ctx_bottleneck=hdr.s3d_global_ctx_bottleneck,
                num_layers=hdr.s3d_num_layers, node_in_dim=hdr.s3d_node_in_dim, edge_in_dim=hdr.s3d_edge_in_dim,
            )
            _, stride = compute_member_layout(s3d_specs)
            if stride != hdr.s3d_member_stride_bytes:
                raise ValueError(f"PVVEP08 s3d stride mismatch: {stride} != {hdr.s3d_member_stride_bytes}")
            for m_idx in range(hdr.num_members_3d):
                mv = read_member_view(
                    mm, view, hdr.s3d_payload_offset + m_idx * stride, stride, s3d_specs, self.path.name, f"s3d[{m_idx}]"
                )
                if bool(np.any(mv.tensors["indel_hb_weights"] < 0.0)):
                    raise ValueError(f"{self.path}: s3d[{m_idx}] negative indel_hb_weights")
                pw = mv.tensors["s3d_phys_skip_weights"]
                if bool(np.any(pw[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN] < 0.0)):
                    raise ValueError(f"{self.path}: s3d[{m_idx}] negative s3d_phys_skip_weights")
                if bool(np.any(pw[PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN:] != 0.0)):
                    raise ValueError(f"{self.path}: s3d[{m_idx}] non-zero s3d_phys_skip_weights padding")
                self.s3d_members.append(mv)

        if hdr.has_evo:
            evo_specs = tensor_specs_evo_v6(
                hidden_dim=hdr.evo_hidden_dim, msg_dim=hdr.evo_msg_dim, ffn_dim=hdr.evo_ffn_dim,
                j_head_hidden=hdr.evo_j_head_hidden, global_ctx_bottleneck=hdr.evo_global_ctx_bottleneck,
                num_layers=hdr.evo_num_layers, node_in_dim=hdr.evo_node_in_dim, edge_in_dim=hdr.evo_edge_in_dim,
                j_low_rank=hdr.evo_j_low_rank, hopfield_rank=hdr.evo_hopfield_rank,
                pssm_skip_hidden=hdr.evo_pssm_skip_hidden, clade_skip_hidden=hdr.evo_clade_skip_hidden,
                boltz_skip_hidden=hdr.evo_boltz_skip_hidden, use_gauss_dca_skip=hdr.evo_use_gauss_dca_skip,
                gauss_dca_skip_hidden=hdr.evo_gauss_dca_skip_hidden,
            )
            _, stride = compute_member_layout(evo_specs)
            if stride != hdr.evo_member_stride_bytes:
                raise ValueError(f"PVVEP08 evo stride mismatch: {stride} != {hdr.evo_member_stride_bytes}")
            for m_idx in range(hdr.num_members_evo):
                mv = read_member_view(
                    mm, view, hdr.evo_payload_offset + m_idx * stride, stride, evo_specs, self.path.name, f"evo[{m_idx}]"
                )
                if hdr.evo_hopfield_rank > 0 and bool(np.any(mv.tensors["hopfield_gamma"] < 0.0)):
                    raise ValueError(f"{self.path}: evo[{m_idx}] negative hopfield_gamma")
                self.evo_members.append(mv)

    def close(self) -> None:
        self.s3d_members.clear()
        self.evo_members.clear()
        if self._mm is not None:
            with contextlib.suppress(BufferError):
                self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> MmapPvvep08Model:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
