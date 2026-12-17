# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy `PVVSHD04` mmap reader (zero `torch`, re-exports `FoldOverrideMap`)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import mmap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import numpy as np
import numpy.typing as npt

from ..constants import (
    BACKBONE_COORD_FLOATS,
    GAUSS_DCA_J_PAIR_DTYPE,
    HEADER_PREFIX_STRUCT,
    NO_OFFSET,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_AUX_CONT_CHANNELS,
    NUM_CLOSURE_3D_CHANNELS,
    NUM_COFACTOR_GEOM_CHANNELS,
    NUM_GNM_DYNAMICS_CHANNELS,
    NUM_HSE_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS,
    NUM_TKF91_INDEL_CHANNELS,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_V4_HEADER_BYTES,
    PVVSHD_V4_MAGIC,
    PVVSHD_V4_NUM_SECTIONS,
    PVVSHD_V4_RECORD_BYTES,
    PVVSHD_V4_VERSION,
    RAW_VEP_RECORD_V4_DTYPE,
    SECTION_DESC_STRUCT,
    MsaDepthTier,
    crc32c,
)
from .fold_override import (
    FOLD_OVERRIDE_SCHEMA_VERSION as FOLD_OVERRIDE_SCHEMA_VERSION,
    FoldOverrideMap as FoldOverrideMap,
    ShardFoldOverride as ShardFoldOverride,
    compute_seq_hash64_sha256 as compute_seq_hash64_sha256,
    load_fold_override as load_fold_override,
    validate_fold_override_sha256_match as validate_fold_override_sha256_match,
)
from .gemme34_sidecar import (
    LW7_CLASS_LUT as LW7_CLASS_LUT,
    PVG34S01_HEADER_BYTES as PVG34S01_HEADER_BYTES,
    PVG34S01_MAGIC as PVG34S01_MAGIC,
    PVG34S01_VERSION as PVG34S01_VERSION,
    Pvg34s01Sidecar as Pvg34s01Sidecar,
    measure_lw7_intra_class_spread as measure_lw7_intra_class_spread,
    sidecar_path_for_shard as sidecar_path_for_shard,
    verify_gemme_ind_pure_lw7 as verify_gemme_ind_pure_lw7,
)

_T = TypeVar("_T", bound=np.generic)


class ShardCorpus(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> PvvshdSampleView: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ApcMiCsrView:
    row_offsets: npt.NDArray[np.uint32]
    edge_dst: npt.NDArray[np.uint16]
    edge_val_f16: npt.NDArray[np.float16]
    base_offset: int

    def neighbors(self, col: int) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.float16]]:
        s = int(self.row_offsets[col]) - self.base_offset
        e = int(self.row_offsets[col + 1]) - self.base_offset
        return self.edge_dst[s:e], self.edge_val_f16[s:e]


@dataclass(frozen=True, slots=True)
class PvvshdSampleView:
    """Zero-copy per-protein `PVVSHD04` view (`owndata == False` on mmap slices)."""

    accession: str
    record: np.void
    aa_u8: npt.NDArray[np.uint8]
    aux_site_flags_u16: npt.NDArray[np.uint16]
    aux_cont_f16: npt.NDArray[np.float16]
    coord_n_ca_c_o_f32: npt.NDArray[np.float32] | None
    coord_mask_u8: npt.NDArray[np.uint8] | None
    coord_qual_f16: npt.NDArray[np.float16] | None
    dssp_3di_u8: npt.NDArray[np.uint8] | None
    hse_up_down_f16: npt.NDArray[np.float16] | None
    sec_conf_n_ca_c_o_f32: npt.NDArray[np.float32] | None
    sec_conf_mask_u8: npt.NDArray[np.uint8] | None
    deep_aa_target_f16: npt.NDArray[np.float16] | None
    phylo_kingdom_rate_f16: npt.NDArray[np.float16] | None
    homolog_aa_u8: npt.NDArray[np.uint8] | None
    pvtopo_posteriors_f16: npt.NDArray[np.float16] | None
    _shard: PvvshdShard

    @property
    def format_version(self) -> int:
        return PVVSHD_V4_VERSION

    @property
    def num_phylo_shells(self) -> int:
        return NUM_PHYLO_SHELLS_V4

    def _tier_slot(self, tier: MsaDepthTier | int) -> int | None:
        dt = int(self.record["tier_dedup_map"][int(tier)])
        return None if dt == NO_TIER_SLOT else dt

    def _opt_slice(self, off_key: str, arr: npt.NDArray[_T], count: int | None = None) -> npt.NDArray[_T] | None:
        off = int(self.record[off_key])
        n = int(self.record["seq_len"]) if count is None else count
        return None if (off == NO_OFFSET or n <= 0) else arr[off : off + n]

    def _evo_slice(self, arr: npt.NDArray[_T], tier: MsaDepthTier | int) -> npt.NDArray[_T] | None:
        off, dt = int(self.record["evo_tier_res_offset"]), self._tier_slot(tier)
        if off == NO_OFFSET or dt is None:
            return None
        l_len = int(self.record["seq_len"])
        base = off + dt * l_len
        return arr[base : base + l_len]

    def shell_profile_u8(self, tier: MsaDepthTier | int, shell: int) -> npt.NDArray[np.uint8] | None:
        rec, dt = self.record, self._tier_slot(tier)
        if int(rec["shell_block_offset"]) == NO_OFFSET or dt is None or not (0 <= int(shell) < NUM_PHYLO_SHELLS_V4):
            return None
        bit = dt * NUM_PHYLO_SHELLS_V4 + int(shell)
        mask = int(rec["shell_present_mask"])
        if ((mask >> bit) & 1) == 0:
            return None
        l_len = int(rec["seq_len"])
        base = int(rec["shell_block_offset"]) + (mask & ((1 << bit) - 1)).bit_count() * l_len
        return self._shard.phylo_shells_u8[base : base + l_len]

    def shell_log1p_neff_f16_for_tier(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None:
        dt = self._tier_slot(tier)
        if dt is None:
            return None
        arr: npt.NDArray[np.float16] = self.record["shell_log1p_neff_v4_f16"]
        return arr[dt * NUM_PHYLO_SHELLS_V4 : (dt + 1) * NUM_PHYLO_SHELLS_V4]

    def tier_scalars_f16(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None:
        off, dt = int(self.record["tier_scalar_offset"]), self._tier_slot(tier)
        if off == NO_OFFSET or dt is None:
            return None
        l_len = int(self.record["seq_len"])
        base = off + dt * l_len
        return self._shard.phylo_tier_scalars_f16[base : base + l_len]

    def _csr_view(
        self, off_key: str, tier: MsaDepthTier | int,
        rows_all: npt.NDArray[np.uint32], dst_all: npt.NDArray[np.uint16], val_all: npt.NDArray[np.float16],
    ) -> ApcMiCsrView | None:
        off, dt = int(self.record[off_key]), self._tier_slot(tier)
        if off == NO_OFFSET or dt is None:
            return None
        l_len = int(self.record["seq_len"])
        r_base = off + dt * (l_len + 1)
        if r_base + l_len + 1 > len(rows_all):
            return None
        rows = rows_all[r_base : r_base + l_len + 1]
        s, e = int(rows[0]), int(rows[-1])
        return ApcMiCsrView(rows, dst_all[s:e], val_all[s:e], s)

    def apc_mi_csr(self, tier: MsaDepthTier | int) -> ApcMiCsrView | None:
        return self._csr_view("apc_row_offset", tier, self._shard.apc_mi_row_offsets_u32, self._shard.apc_mi_edge_dst_u16, self._shard.apc_mi_edge_val_f16)

    def gauss_dca_csr(self, tier: MsaDepthTier | int) -> ApcMiCsrView | None:
        return self._csr_view("gauss_dca_row_offset", tier, self._shard.gauss_dca_row_offsets_u32, self._shard.gauss_dca_edge_dst_u16, self._shard.gauss_dca_edge_frob_f16)

    def evo_clade_jump_u8(self, tier: MsaDepthTier | int) -> npt.NDArray[np.uint8] | None:
        return self._evo_slice(self._shard.evo_clade_jump_u8, tier)

    def evo_clade_depth_u8(self, tier: MsaDepthTier | int) -> npt.NDArray[np.uint8] | None:
        return self._evo_slice(self._shard.evo_clade_depth_u8, tier)

    def gemme_ind_f16(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None:
        return self._evo_slice(self._shard.evo_gemme_ind_f16, tier)

    def boltz_loo_b4_f16(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None:
        return self._evo_slice(self._shard.evo_boltz_loo_b4_f16, tier)

    def boltz_loo_b16_f16(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None:
        return self._evo_slice(self._shard.evo_boltz_loo_b16_f16, tier)

    def tkf91_indel_f16(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None:
        return self._evo_slice(self._shard.evo_tkf91_indel_f16, tier)

    @property
    def gauss_dca_j_pairs(self) -> npt.NDArray[np.void] | None:
        return self._opt_slice("gauss_dca_j_offset", self._shard.gauss_dca_j_pairs, int(self.record["gauss_dca_j_count"]))

    @property
    def gnm_dynamics_f16(self) -> npt.NDArray[np.float16] | None:
        return self._opt_slice("coord_offset", self._shard.gnm_dynamics_f16)

    @property
    def indel_hmm_trans_f16(self) -> npt.NDArray[np.float16] | None:
        return self._opt_slice("msa_res_offset", self._shard.indel_hmm_trans_f16)

    @property
    def indel_hmm_valid_u8(self) -> npt.NDArray[np.uint8] | None:
        return self._opt_slice("msa_res_offset", self._shard.indel_hmm_valid_u8)

    @property
    def indel_ins_aa_u8(self) -> npt.NDArray[np.uint8] | None:
        return self._opt_slice("msa_res_offset", self._shard.indel_ins_aa_u8)

    @property
    def partner_coord_n_ca_c_o_f32(self) -> npt.NDArray[np.float32] | None:
        return self._opt_slice("partner_offset", self._shard.partner_coord_n_ca_c_o_f32, int(self.record["partner_count"]))

    @property
    def partner_meta_u32(self) -> npt.NDArray[np.uint32] | None:
        return self._opt_slice("partner_offset", self._shard.partner_meta_u32, int(self.record["partner_count"]))

    @property
    def cofactor_class_mask_u16(self) -> npt.NDArray[np.uint16] | None:
        return self._opt_slice("coord_offset", self._shard.cofactor_class_mask_u16)

    @property
    def cofactor_geom_f16(self) -> npt.NDArray[np.float16] | None:
        return self._opt_slice("coord_offset", self._shard.cofactor_geom_f16)

    @property
    def closure_3d_f16(self) -> npt.NDArray[np.float16] | None:
        return self._opt_slice("coord_offset", self._shard.closure_3d_f16)

    @property
    def indel_ss_class_u8(self) -> npt.NDArray[np.uint8] | None:
        return self._opt_slice("coord_offset", self._shard.indel_ss_class_u8)


_SHARD_ARRAY_ATTRS = (
    "records", "accession_offsets", "accession_bytes", "aa_u8", "aux_site_flags_u16", "aux_cont_f16",
    "coord_n_ca_c_o_f32", "coord_mask_u8", "coord_qual_f16", "sec_conf_n_ca_c_o_f32", "sec_conf_mask_u8",
    "phylo_shells_u8", "phylo_tier_scalars_f16", "deep_aa_target_f16", "phylo_kingdom_rate_f16",
    "homolog_aa_u8", "apc_mi_row_offsets_u32", "apc_mi_edge_dst_u16", "apc_mi_edge_val_f16",
    "pvtopo_posteriors_f16", "dssp_3di_u8", "hse_up_down_f16", "evo_clade_jump_u8", "evo_clade_depth_u8",
    "indel_hmm_trans_f16", "indel_hmm_valid_u8", "indel_ins_aa_u8", "partner_coord_n_ca_c_o_f32",
    "partner_meta_u32", "cofactor_class_mask_u16", "cofactor_geom_f16", "closure_3d_f16",
    "indel_ss_class_u8", "evo_gemme_ind_f16", "evo_boltz_loo_b4_f16", "evo_boltz_loo_b16_f16", "evo_tkf91_indel_f16",
    "gauss_dca_row_offsets_u32", "gauss_dca_edge_dst_u16", "gauss_dca_edge_frob_f16",
    "gauss_dca_j_pairs", "gnm_dynamics_f16",
)


class PvvshdShard:
    """Zero-copy read-only `mmap` handle over a single 64B-aligned `PVVSHD04` shard."""

    def __init__(
        self,
        path: str | Path,
        verify_checksums: bool = False,
        *,
        gemme_ind_sidecar_dir: str | Path | None = None,
    ) -> None:
        self.path: Path = Path(path)
        self._gemme_ind_sidecar_dir: Path | None = Path(gemme_ind_sidecar_dir) if gemme_ind_sidecar_dir is not None else None
        self._gemme_sidecar: Pvg34s01Sidecar | None = None
        self._fh: io.BufferedReader | None = self.path.open("rb")
        self._mmap: mmap.mmap | None = None
        self._mv: memoryview | None = None
        try:
            self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mmap)
            self._parse_v4(verify_checksums=verify_checksums)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for attr in _SHARD_ARRAY_ATTRS:
            if hasattr(self, attr):
                delattr(self, attr)
        if self._gemme_sidecar is not None:
            self._gemme_sidecar.close()
            self._gemme_sidecar = None
        if self._mv is not None:
            self._mv.release()
            self._mv = None
        if self._mmap is not None:
            with contextlib.suppress(BufferError):
                self._mmap.close()
            self._mmap = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> PvvshdShard:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _parse_v4(self, verify_checksums: bool) -> None:
        assert self._mv is not None and self._mmap is not None
        nbytes = len(self._mv)
        if nbytes < PVVSHD_V4_HEADER_BYTES or (nbytes % PVVSHD_SECTION_ALIGN) != 0:
            raise ValueError(f"{self.path}: invalid PVVSHD04 size {nbytes}")
        (
            magic, version, shard_index, num_records, num_sections, flags, record_bytes,
            total_residues, total_3d_residues, total_msa_residues, total_apc_edges,
            payload_sha256, _res, header_crc,
        ) = HEADER_PREFIX_STRUCT.unpack_from(self._mv, 0)
        if magic != PVVSHD_V4_MAGIC or version != PVVSHD_V4_VERSION:
            raise ValueError(f"{self.path}: expected PVVSHD04 v4, got magic={magic!r} version={version}")
        if num_sections != PVVSHD_V4_NUM_SECTIONS or record_bytes != PVVSHD_V4_RECORD_BYTES:
            raise ValueError(f"{self.path}: unexpected num_sections={num_sections} record_bytes={record_bytes}")
        hdr_copy = bytearray(self._mv[:PVVSHD_V4_HEADER_BYTES])
        hdr_copy[124:128] = b"\x00\x00\x00\x00"
        if crc32c(hdr_copy) != header_crc:
            raise ValueError(f"{self.path}: header CRC-32C mismatch")

        self.format_version = PVVSHD_V4_VERSION
        self.shard_index, self.num_records, self.flags = int(shard_index), int(num_records), int(flags)
        self.total_residues, self.total_3d_residues = int(total_residues), int(total_3d_residues)
        self.total_msa_residues, self.total_apc_edges = int(total_msa_residues), int(total_apc_edges)
        self.payload_sha256 = bytes(payload_sha256)
        self.sections: list[tuple[int, int, int, int]] = []
        for idx in range(PVVSHD_V4_NUM_SECTIONS):
            off, byte_len, sec_crc, elem_size = SECTION_DESC_STRUCT.unpack_from(self._mv, 128 + idx * 24)
            if off < PVVSHD_V4_HEADER_BYTES or (off % PVVSHD_SECTION_ALIGN) != 0 or off + byte_len > nbytes:
                raise ValueError(f"{self.path}: section {idx} unaligned/OOB")
            if verify_checksums:
                with self._mv[off : off + byte_len] as sec_mv:
                    if crc32c(sec_mv) != sec_crc:
                        raise ValueError(f"{self.path}: section {idx} CRC-32C mismatch")
            self.sections.append((int(off), int(byte_len), int(sec_crc), int(elem_size)))
        if verify_checksums:
            with self._mv[PVVSHD_V4_HEADER_BYTES:] as payload_mv:
                if hashlib.sha256(payload_mv).digest() != payload_sha256:
                    raise ValueError(f"{self.path}: payload_sha256 mismatch")

        mm = self._mmap

        def _raw(sec_idx: int, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
            off, byte_len, _, _ = self.sections[sec_idx]
            dt: np.dtype[Any] = np.dtype(dtype)
            if byte_len % dt.itemsize != 0:
                raise ValueError(f"{self.path}: section {sec_idx} byte_len={byte_len} not divisible by {dt.itemsize}")
            return np.frombuffer(mm, dtype=dt, count=byte_len // dt.itemsize, offset=0 if byte_len == 0 else off)

        self.records: npt.NDArray[np.void] = _raw(0, RAW_VEP_RECORD_V4_DTYPE)
        if len(self.records) != self.num_records:
            raise ValueError(f"{self.path}: records count {len(self.records)} != {self.num_records}")
        self.accession_offsets: npt.NDArray[np.uint32] = _raw(1, "<u4")
        self.accession_bytes: npt.NDArray[np.uint8] = _raw(2, np.uint8)
        self.aa_u8: npt.NDArray[np.uint8] = _raw(3, np.uint8)
        self.aux_site_flags_u16: npt.NDArray[np.uint16] = _raw(4, "<u2")
        self.aux_cont_f16: npt.NDArray[np.float16] = _raw(5, "<f2").reshape(-1, NUM_AUX_CONT_CHANNELS)
        self.coord_n_ca_c_o_f32: npt.NDArray[np.float32] = _raw(6, "<f4").reshape(-1, BACKBONE_COORD_FLOATS)
        self.coord_mask_u8: npt.NDArray[np.uint8] = _raw(7, np.uint8)
        self.coord_qual_f16: npt.NDArray[np.float16] = _raw(8, "<f2")
        self.sec_conf_n_ca_c_o_f32: npt.NDArray[np.float32] = _raw(9, "<f4").reshape(-1, BACKBONE_COORD_FLOATS)
        self.sec_conf_mask_u8: npt.NDArray[np.uint8] = _raw(10, np.uint8)
        self.phylo_shells_u8: npt.NDArray[np.uint8] = _raw(11, np.uint8).reshape(-1, NUM_AA_CHANNELS)
        self.phylo_tier_scalars_f16: npt.NDArray[np.float16] = _raw(12, "<f2").reshape(-1, NUM_TIER_SCALAR_CHANNELS)
        self.deep_aa_target_f16: npt.NDArray[np.float16] = _raw(13, "<f2").reshape(-1, NUM_AA_CHANNELS)
        self.phylo_kingdom_rate_f16: npt.NDArray[np.float16] = _raw(14, "<f2").reshape(-1, NUM_KINGDOM_RATE_CHANNELS)
        self.homolog_aa_u8: npt.NDArray[np.uint8] = _raw(15, np.uint8)
        self.apc_mi_row_offsets_u32: npt.NDArray[np.uint32] = _raw(16, "<u4")
        self.apc_mi_edge_dst_u16: npt.NDArray[np.uint16] = _raw(17, "<u2")
        self.apc_mi_edge_val_f16: npt.NDArray[np.float16] = _raw(18, "<f2")
        self.pvtopo_posteriors_f16: npt.NDArray[np.float16] = _raw(19, "<f2").reshape(-1, NUM_PVTOPO_STATES)
        self.dssp_3di_u8: npt.NDArray[np.uint8] = _raw(20, np.uint8)
        self.hse_up_down_f16: npt.NDArray[np.float16] = _raw(21, "<f2").reshape(-1, NUM_HSE_CHANNELS)
        self.evo_clade_jump_u8: npt.NDArray[np.uint8] = _raw(22, np.uint8).reshape(-1, NUM_AA_CHANNELS)
        self.evo_clade_depth_u8: npt.NDArray[np.uint8] = _raw(23, np.uint8).reshape(-1, NUM_AA_CHANNELS)
        self.indel_hmm_trans_f16: npt.NDArray[np.float16] = _raw(24, "<f2").reshape(-1, NUM_INDEL_HMM_CHANNELS)
        self.indel_hmm_valid_u8: npt.NDArray[np.uint8] = _raw(25, np.uint8)
        self.indel_ins_aa_u8: npt.NDArray[np.uint8] = _raw(26, np.uint8).reshape(-1, NUM_AA_CHANNELS)
        self.partner_coord_n_ca_c_o_f32: npt.NDArray[np.float32] = _raw(27, "<f4").reshape(-1, 4, 3)
        self.partner_meta_u32: npt.NDArray[np.uint32] = _raw(28, "<u4")
        self.cofactor_class_mask_u16: npt.NDArray[np.uint16] = _raw(29, "<u2")
        self.cofactor_geom_f16: npt.NDArray[np.float16] = _raw(30, "<f2").reshape(-1, NUM_COFACTOR_GEOM_CHANNELS)
        self.closure_3d_f16: npt.NDArray[np.float16] = _raw(31, "<f2").reshape(-1, NUM_CLOSURE_3D_CHANNELS)
        self.indel_ss_class_u8: npt.NDArray[np.uint8] = _raw(32, np.uint8)
        sec34_arr: npt.NDArray[np.float16] = _raw(34, "<f2").reshape(-1, NUM_AA_CHANNELS)
        if self._gemme_ind_sidecar_dir is not None:
            self._gemme_sidecar = Pvg34s01Sidecar(
                sidecar_path_for_shard(self._gemme_ind_sidecar_dir, self.path),
                expected_num_records=self.num_records,
                expected_num_tier_res=int(sec34_arr.shape[0]),
                expected_parent_sec35_crc32c=self.sections[35][2],
                verify_checksums=verify_checksums,
            )
            self.evo_gemme_ind_f16: npt.NDArray[np.float16] = self._gemme_sidecar.data
        else:
            self.evo_gemme_ind_f16 = sec34_arr
        self.evo_boltz_loo_b4_f16: npt.NDArray[np.float16] = _raw(35, "<f2").reshape(-1, NUM_AA_CHANNELS)
        self.evo_boltz_loo_b16_f16: npt.NDArray[np.float16] = _raw(36, "<f2").reshape(-1, NUM_AA_CHANNELS)
        self.evo_tkf91_indel_f16: npt.NDArray[np.float16] = _raw(37, "<f2").reshape(-1, NUM_TKF91_INDEL_CHANNELS)
        self.gauss_dca_row_offsets_u32: npt.NDArray[np.uint32] = _raw(38, "<u4")
        self.gauss_dca_edge_dst_u16: npt.NDArray[np.uint16] = _raw(39, "<u2")
        self.gauss_dca_edge_frob_f16: npt.NDArray[np.float16] = _raw(40, "<f2")
        self.gauss_dca_j_pairs: npt.NDArray[np.void] = _raw(41, GAUSS_DCA_J_PAIR_DTYPE)
        self.gnm_dynamics_f16: npt.NDArray[np.float16] = _raw(42, "<f2").reshape(-1, NUM_GNM_DYNAMICS_CHANNELS)

    def __len__(self) -> int:
        return self.num_records

    def accession_at(self, idx: int) -> str:
        s, e = int(self.accession_offsets[idx]), int(self.accession_offsets[idx + 1])
        return bytes(self.accession_bytes[s:e]).decode("utf-8")

    def sample(self, idx: int) -> PvvshdSampleView:
        rec = self.records[idx]
        l_len, res_off = int(rec["seq_len"]), int(rec["res_offset"])
        c_off = int(rec["coord_offset"])
        has_c = c_off != NO_OFFSET
        sc_off, extra = int(rec["sec_conf_offset"]), max(0, int(rec["num_conformers"]) - 1)
        has_sc = sc_off != NO_OFFSET and extra > 0
        m_off, has_m = int(rec["msa_res_offset"]), int(rec["msa_res_offset"]) != NO_OFFSET
        h_off, h_cnt = int(rec["homolog_offset"]), int(rec["homolog_count"])
        p_off = int(rec["pvtopo_offset"])
        return PvvshdSampleView(
            accession=self.accession_at(idx), record=rec,
            aa_u8=self.aa_u8[res_off : res_off + l_len],
            aux_site_flags_u16=self.aux_site_flags_u16[res_off : res_off + l_len],
            aux_cont_f16=self.aux_cont_f16[res_off : res_off + l_len],
            coord_n_ca_c_o_f32=self.coord_n_ca_c_o_f32[c_off : c_off + l_len] if has_c else None,
            coord_mask_u8=self.coord_mask_u8[c_off : c_off + l_len] if has_c else None,
            coord_qual_f16=self.coord_qual_f16[c_off : c_off + l_len] if has_c else None,
            dssp_3di_u8=self.dssp_3di_u8[c_off : c_off + l_len] if has_c else None,
            hse_up_down_f16=self.hse_up_down_f16[c_off : c_off + l_len] if has_c else None,
            sec_conf_n_ca_c_o_f32=self.sec_conf_n_ca_c_o_f32[sc_off : sc_off + extra * l_len].reshape(extra, l_len, BACKBONE_COORD_FLOATS) if has_sc else None,
            sec_conf_mask_u8=self.sec_conf_mask_u8[sc_off : sc_off + extra * l_len].reshape(extra, l_len) if has_sc else None,
            deep_aa_target_f16=self.deep_aa_target_f16[m_off : m_off + l_len] if has_m else None,
            phylo_kingdom_rate_f16=self.phylo_kingdom_rate_f16[m_off : m_off + l_len] if has_m else None,
            homolog_aa_u8=self.homolog_aa_u8[h_off : h_off + h_cnt * l_len].reshape(h_cnt, l_len) if (h_off != NO_OFFSET and h_cnt > 0) else None,
            pvtopo_posteriors_f16=self.pvtopo_posteriors_f16[p_off : p_off + l_len] if p_off != NO_OFFSET else None,
            _shard=self,
        )


class PvvshdCorpus:
    """Multi-shard zero-copy `mmap` `PVVSHD04` corpus indexed by CV fold."""

    def __init__(
        self,
        shard_dir: str | Path,
        folds: set[int] | None = None,
        verify_checksums: bool = False,
        *,
        gemme_ind_sidecar_dir: str | Path | None = None,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.gemme_ind_sidecar_dir: Path | None = Path(gemme_ind_sidecar_dir) if gemme_ind_sidecar_dir is not None else None
        raw_manifest = json.loads((self.shard_dir / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"{self.shard_dir / 'manifest.json'}: manifest must be a JSON object")
        self.manifest: dict[str, Any] = raw_manifest
        self.shards: list[PvvshdShard] = []
        self.index: list[tuple[int, int]] = []
        try:
            for s_idx, entry in enumerate(self.manifest["shards"]):
                shard = PvvshdShard(
                    self.shard_dir / str(entry["filename"]),
                    verify_checksums=verify_checksums,
                    gemme_ind_sidecar_dir=self.gemme_ind_sidecar_dir,
                )
                self.shards.append(shard)
                if folds is None:
                    self.index.extend((s_idx, r_idx) for r_idx in range(len(shard)))
                else:
                    self.index.extend((s_idx, r_idx) for r_idx, f_val in enumerate(shard.records["fold_id"].tolist()) if int(f_val) in folds)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for shard in self.shards:
            shard.close()
        self.shards.clear()

    def __enter__(self) -> PvvshdCorpus:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> PvvshdSampleView:
        s_idx, r_idx = self.index[idx]
        return self.shards[s_idx].sample(r_idx)
