# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy mmap PVVSHD01/PVVSHD02/PVVSHD03/PVVSHD04 shard reader and optional PyTorch Dataset wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import mmap
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    BACKBONE_COORD_FLOATS,
    GAUSS_DCA_J_PAIR_DTYPE,
    HEADER_PREFIX_STRUCT,
    MsaDepthTier,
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
    NUM_PHYLO_SHELLS,
    NUM_PHYLO_SHELLS_V4,
    NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS,
    NUM_TKF91_INDEL_CHANNELS,
    PVVSHD_HEADER_BYTES,
    PVVSHD_MAGIC,
    PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_V2_MAGIC,
    PVVSHD_V2_NUM_SECTIONS,
    PVVSHD_V2_RECORD_BYTES,
    PVVSHD_V2_VERSION,
    PVVSHD_V3_MAGIC,
    PVVSHD_V3_NUM_SECTIONS,
    PVVSHD_V3_RECORD_BYTES,
    PVVSHD_V3_VERSION,
    PVVSHD_V4_HEADER_BYTES,
    PVVSHD_V4_MAGIC,
    PVVSHD_V4_NUM_SECTIONS,
    PVVSHD_V4_RECORD_BYTES,
    PVVSHD_V4_VERSION,
    PVVSHD_VERSION,
    RAW_VEP_RECORD_DTYPE,
    RAW_VEP_RECORD_V2_DTYPE,
    RAW_VEP_RECORD_V4_DTYPE,
    SECTION_DESC_STRUCT,
    crc32c,
)


@dataclass(frozen=True)
class ApcMiCsrView:
    """Zero-copy APC-MI CSR view with explicit `base_offset` to index `edge_dst`/`edge_val_f16`."""

    row_offsets: np.ndarray
    edge_dst: np.ndarray
    edge_val_f16: np.ndarray
    base_offset: int

    def neighbors(self, col: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns zero-copy `(dst_u16, val_f16)` slices for anchor residue `col`."""
        s = int(self.row_offsets[col]) - self.base_offset
        e = int(self.row_offsets[col + 1]) - self.base_offset
        return self.edge_dst[s:e], self.edge_val_f16[s:e]


@dataclass(frozen=True)
class PvvshdSampleView:
    """Zero-copy per-protein view (`owndata == False` on every numpy slice)."""

    accession: str
    record: np.void
    aa_u8: np.ndarray
    aux_site_flags_u16: np.ndarray
    aux_cont_f16: np.ndarray
    coord_n_ca_c_o_f32: np.ndarray | None
    coord_mask_u8: np.ndarray | None
    coord_qual_f16: np.ndarray | None
    dssp_3di_u8: np.ndarray | None
    hse_up_down_f16: np.ndarray | None
    sec_conf_n_ca_c_o_f32: np.ndarray | None
    sec_conf_mask_u8: np.ndarray | None
    deep_aa_target_f16: np.ndarray | None
    phylo_kingdom_rate_f16: np.ndarray | None
    homolog_aa_u8: np.ndarray | None
    pvtopo_posteriors_f16: np.ndarray | None
    _shard: PvvshdShard

    def shell_profile_u8(self, tier: MsaDepthTier | int, shell: int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` uint8 simplex view for `(tier, shell)`, or `None` if unpopulated."""
        rec = self.record
        if int(rec["shell_block_offset"]) == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        n_shells = NUM_PHYLO_SHELLS_V4 if self._shard.format_version == PVVSHD_V4_VERSION else NUM_PHYLO_SHELLS
        if int(shell) < 0 or int(shell) >= n_shells:
            return None
        bit = dt * n_shells + int(shell)
        mask = int(rec["shell_present_mask"])
        if ((mask >> bit) & 1) == 0:
            return None
        slot = (mask & ((1 << bit) - 1)).bit_count()
        l_len = int(rec["seq_len"])
        base = int(rec["shell_block_offset"]) + slot * l_len
        return self._shard.phylo_shells_u8[base : base + l_len]

    @property
    def format_version(self) -> int:
        return int(self._shard.format_version)

    @property
    def num_phylo_shells(self) -> int:
        return NUM_PHYLO_SHELLS_V4 if self._shard.format_version == PVVSHD_V4_VERSION else NUM_PHYLO_SHELLS

    def shell_log1p_neff_f16_for_tier(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[3]` (v1-v3) or `[5]` (v4) `shell_log1p_neff` slice for `tier`."""
        rec = self.record
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        if self._shard.format_version == PVVSHD_V4_VERSION:
            arr = rec["shell_log1p_neff_v4_f16"]
            return arr[dt * NUM_PHYLO_SHELLS_V4 : (dt + 1) * NUM_PHYLO_SHELLS_V4]
        arr = rec["shell_log1p_neff_f16"]
        return arr[dt * NUM_PHYLO_SHELLS : (dt + 1) * NUM_PHYLO_SHELLS]

    def tier_scalars_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 4]` float16 view `[t_jet, branch_rate, gap_frac, ins_rate]`."""
        rec = self.record
        if int(rec["tier_scalar_offset"]) == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = int(rec["tier_scalar_offset"]) + dt * l_len
        return self._shard.phylo_tier_scalars_f16[base : base + l_len]

    def apc_mi_csr(self, tier: MsaDepthTier | int) -> ApcMiCsrView | None:
        """Returns zero-copy `ApcMiCsrView` (`row_offsets[L+1]`, `edge_dst[E]`, `edge_val_f16[E]`, `base_offset`)."""
        rec = self.record
        if int(rec["apc_row_offset"]) == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        r_base = int(rec["apc_row_offset"]) + dt * (l_len + 1)
        row_offsets = self._shard.apc_mi_row_offsets_u32[r_base : r_base + l_len + 1]
        e_start = int(row_offsets[0])
        e_end = int(row_offsets[-1])
        return ApcMiCsrView(
            row_offsets=row_offsets,
            edge_dst=self._shard.apc_mi_edge_dst_u16[e_start:e_end],
            edge_val_f16=self._shard.apc_mi_edge_val_f16[e_start:e_end],
            base_offset=e_start,
        )

    def evo_clade_jump_u8(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` uint8 closest-homolog identity view for `tier`, or `None` on v1/absent."""
        arr = self._shard.evo_clade_jump_u8
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def evo_clade_depth_u8(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` uint8 Ekeberg depth-support view for `tier`, or `None` on v1/absent."""
        arr = self._shard.evo_clade_depth_u8
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def gemme_epi_wtfree_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` float16 WT-free LOO GEMME epistatic view for `tier`, or `None` on v1/v2/absent."""
        arr = self._shard.evo_gemme_epi_f16
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def gemme_ind_wtfree_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` float16 WT-free homolog-only GEMME independent view for `tier`, or `None` on v1/v2/absent."""
        arr = self._shard.evo_gemme_ind_f16
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def boltz_loo_b4_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` float16 Boltzmann-LOO (beta=4) view for `tier`, or `None` on v1-v3/absent."""
        arr = self._shard.evo_boltz_loo_b4_f16
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def boltz_loo_b16_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` float16 Boltzmann-LOO (beta=16) view for `tier`, or `None` on v1-v3/absent."""
        arr = self._shard.evo_boltz_loo_b16_f16
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def tkf91_indel_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 4]` float16 TKF91 phylogenetic indel persistence view for `tier`, or `None`."""
        arr = self._shard.evo_tkf91_indel_f16
        if arr is None:
            return None
        rec = self.record
        evo_off = int(rec["evo_tier_res_offset"])
        if evo_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = evo_off + dt * l_len
        return arr[base : base + l_len]

    def gauss_dca_csr(self, tier: MsaDepthTier | int) -> ApcMiCsrView | None:
        """Returns zero-copy `ApcMiCsrView` over `PVVSHD04` GaussDCA(lambda=0.8) direct-contact CSR for `tier`."""
        row_all = self._shard.gauss_dca_row_offsets_u32
        dst_all = self._shard.gauss_dca_edge_dst_u16
        val_all = self._shard.gauss_dca_edge_frob_f16
        if row_all is None or dst_all is None or val_all is None:
            return None
        rec = self.record
        g_off = int(rec["gauss_dca_row_offset"])
        if g_off == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        r_base = g_off + dt * (l_len + 1)
        if r_base + l_len + 1 > len(row_all):
            return None
        row_offsets = row_all[r_base : r_base + l_len + 1]
        e_start = int(row_offsets[0])
        e_end = int(row_offsets[-1])
        return ApcMiCsrView(
            row_offsets=row_offsets,
            edge_dst=dst_all[e_start:e_end],
            edge_val_f16=val_all[e_start:e_end],
            base_offset=e_start,
        )

    @property
    def gauss_dca_j_pairs(self) -> np.ndarray | None:
        """Returns zero-copy `[G]` structured `GAUSS_DCA_J_PAIR_DTYPE` slice (Full tier only), or `None`."""
        arr = self._shard.gauss_dca_j_pairs
        if arr is None:
            return None
        rec = self.record
        j_off = int(rec["gauss_dca_j_offset"])
        j_cnt = int(rec["gauss_dca_j_count"])
        if j_off == NO_OFFSET or j_cnt == 0:
            return None
        return arr[j_off : j_off + j_cnt]

    @property
    def gnm_dynamics_f16(self) -> np.ndarray | None:
        """Returns zero-copy `[L, 3]` float16 GNM spectral mechanics `[msf, fast_stiffness, mean_reff]`, or `None`."""
        arr = self._shard.gnm_dynamics_f16
        if arr is None:
            return None
        c_off = int(self.record["coord_offset"])
        if c_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[c_off : c_off + l_len]

    @property
    def phys_ddg_f16(self) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` float16 pure-physics side-chain ddG proxy, or `None`."""
        arr = self._shard.phys_ddg_f16
        if arr is None:
            return None
        c_off = int(self.record["coord_offset"])
        if c_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[c_off : c_off + l_len]

    @property
    def indel_hmm_trans_f16(self) -> np.ndarray | None:
        """Returns zero-copy `[L, 4]` float16 Durbin affine indel transitions `[p_md, p_dd, p_mi, p_ii]`, or `None`."""
        arr = self._shard.indel_hmm_trans_f16
        if arr is None:
            return None
        m_off = int(self.record["msa_res_offset"])
        if m_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[m_off : m_off + l_len]

    @property
    def indel_hmm_valid_u8(self) -> np.ndarray | None:
        """Returns zero-copy `[L]` uint8 4-bit Durbin indel HMM validity mask, or `None`."""
        arr = self._shard.indel_hmm_valid_u8
        if arr is None:
            return None
        m_off = int(self.record["msa_res_offset"])
        if m_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[m_off : m_off + l_len]

    @property
    def indel_ins_aa_u8(self) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` uint8 quantized insertion AA simplex, or `None`."""
        arr = self._shard.indel_ins_aa_u8
        if arr is None:
            return None
        m_off = int(self.record["msa_res_offset"])
        if m_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[m_off : m_off + l_len]

    @property
    def partner_coord_n_ca_c_o_f32(self) -> np.ndarray | None:
        """Returns zero-copy `[P, 4, 3]` float32 BioAssembly 1 partner backbones, or `None` when absent."""
        arr = self._shard.partner_coord_n_ca_c_o_f32
        if arr is None:
            return None
        p_off = int(self.record["partner_offset"])
        p_cnt = int(self.record["partner_count"])
        if p_off == NO_OFFSET or p_cnt == 0:
            return None
        return arr[p_off : p_off + p_cnt]

    @property
    def partner_meta_u32(self) -> np.ndarray | None:
        """Returns zero-copy `[P]` uint32 packed `(chain_id | (orig_res_idx << 16))`, or `None` when absent."""
        arr = self._shard.partner_meta_u32
        if arr is None:
            return None
        p_off = int(self.record["partner_offset"])
        p_cnt = int(self.record["partner_count"])
        if p_off == NO_OFFSET or p_cnt == 0:
            return None
        return arr[p_off : p_off + p_cnt]

    @property
    def cofactor_class_mask_u16(self) -> np.ndarray | None:
        """Returns zero-copy `[L]` uint16 AA-agnostic 10-bit pocket bitmask, or `None`."""
        arr = self._shard.cofactor_class_mask_u16
        if arr is None:
            return None
        c_off = int(self.record["coord_offset"])
        if c_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[c_off : c_off + l_len]

    @property
    def cofactor_geom_f16(self) -> np.ndarray | None:
        """Returns zero-copy `[L, 2]` float16 pocket `[min_dist_norm, donor_density_norm]`, or `None`."""
        arr = self._shard.cofactor_geom_f16
        if arr is None:
            return None
        c_off = int(self.record["coord_offset"])
        if c_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[c_off : c_off + l_len]

    @property
    def closure_3d_f16(self) -> np.ndarray | None:
        """Returns zero-copy `[L, 5]` float16 sequence-free 3D closure & H-bond geometry, or `None`."""
        arr = self._shard.closure_3d_f16
        if arr is None:
            return None
        c_off = int(self.record["coord_offset"])
        if c_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[c_off : c_off + l_len]

    @property
    def indel_ss_class_u8(self) -> np.ndarray | None:
        """Returns zero-copy `[L]` uint8 backbone-only `IndelSsClass | (ca_bridge_valid << 7)`, or `None`."""
        arr = self._shard.indel_ss_class_u8
        if arr is None:
            return None
        c_off = int(self.record["coord_offset"])
        if c_off == NO_OFFSET:
            return None
        l_len = int(self.record["seq_len"])
        return arr[c_off : c_off + l_len]


class PvvshdShard:
    """Zero-copy read-only `mmap` handle over a single 64B-aligned `PVVSHD01`, `PVVSHD02`, or `PVVSHD03` shard."""

    def __init__(self, path: str | Path, verify_checksums: bool = False) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        try:
            self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mmap)
            self._parse_header_and_sections(verify_checksums=verify_checksums)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for attr in (
            "records",
            "accession_offsets",
            "accession_bytes",
            "aa_u8",
            "aux_site_flags_u16",
            "aux_cont_f16",
            "coord_n_ca_c_o_f32",
            "coord_mask_u8",
            "coord_qual_f16",
            "sec_conf_n_ca_c_o_f32",
            "sec_conf_mask_u8",
            "phylo_shells_u8",
            "phylo_tier_scalars_f16",
            "deep_aa_target_f16",
            "phylo_kingdom_rate_f16",
            "homolog_aa_u8",
            "apc_mi_row_offsets_u32",
            "apc_mi_edge_dst_u16",
            "apc_mi_edge_val_f16",
            "pvtopo_posteriors_f16",
            "dssp_3di_u8",
            "hse_up_down_f16",
            "evo_clade_jump_u8",
            "evo_clade_depth_u8",
            "indel_hmm_trans_f16",
            "indel_hmm_valid_u8",
            "indel_ins_aa_u8",
            "partner_coord_n_ca_c_o_f32",
            "partner_meta_u32",
            "cofactor_class_mask_u16",
            "cofactor_geom_f16",
            "closure_3d_f16",
            "indel_ss_class_u8",
            "evo_gemme_epi_f16",
            "evo_gemme_ind_f16",
            "evo_boltz_loo_b4_f16",
            "evo_boltz_loo_b16_f16",
            "evo_tkf91_indel_f16",
            "gauss_dca_row_offsets_u32",
            "gauss_dca_edge_dst_u16",
            "gauss_dca_edge_frob_f16",
            "gauss_dca_j_pairs",
            "gnm_dynamics_f16",
            "phys_ddg_f16",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        if hasattr(self, "_mv") and self._mv is not None:
            self._mv.release()
            self._mv = None
        if hasattr(self, "_mmap") and self._mmap is not None:
            try:
                self._mmap.close()
            except BufferError:
                # Active exception traceback frames or caller views may still reference
                # exported mmap slices; drop our handle so GC unmaps once views release,
                # without masking the originating exception.
                pass
            self._mmap = None
        if hasattr(self, "_fh") and self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> PvvshdShard:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _parse_header_and_sections(self, verify_checksums: bool) -> None:
        nbytes = len(self._mv)
        if nbytes < PVVSHD_HEADER_BYTES or (nbytes % PVVSHD_SECTION_ALIGN) != 0:
            raise ValueError(f"{self.path}: invalid shard size {nbytes} (must be >= 1024 and 64B-aligned)")

        (
            magic,
            version,
            shard_index,
            num_records,
            num_sections,
            flags,
            record_bytes,
            total_residues,
            total_3d_residues,
            total_msa_residues,
            total_apc_edges,
            payload_sha256,
            _reserved_prefix,
            header_crc,
        ) = HEADER_PREFIX_STRUCT.unpack_from(self._mv, 0)

        if magic == PVVSHD_MAGIC:
            expected_version = PVVSHD_VERSION
            expected_header_bytes = PVVSHD_HEADER_BYTES
            expected_sections = PVVSHD_NUM_SECTIONS
            expected_record_bytes = PVVSHD_RECORD_BYTES
            record_dtype = RAW_VEP_RECORD_DTYPE
        elif magic == PVVSHD_V2_MAGIC:
            expected_version = PVVSHD_V2_VERSION
            expected_header_bytes = PVVSHD_HEADER_BYTES
            expected_sections = PVVSHD_V2_NUM_SECTIONS
            expected_record_bytes = PVVSHD_V2_RECORD_BYTES
            record_dtype = RAW_VEP_RECORD_V2_DTYPE
        elif magic == PVVSHD_V3_MAGIC:
            expected_version = PVVSHD_V3_VERSION
            expected_header_bytes = PVVSHD_HEADER_BYTES
            expected_sections = PVVSHD_V3_NUM_SECTIONS
            expected_record_bytes = PVVSHD_V3_RECORD_BYTES
            record_dtype = RAW_VEP_RECORD_V2_DTYPE
        elif magic == PVVSHD_V4_MAGIC:
            expected_version = PVVSHD_V4_VERSION
            expected_header_bytes = PVVSHD_V4_HEADER_BYTES
            expected_sections = PVVSHD_V4_NUM_SECTIONS
            expected_record_bytes = PVVSHD_V4_RECORD_BYTES
            record_dtype = RAW_VEP_RECORD_V4_DTYPE
        else:
            raise ValueError(
                f"{self.path}: bad magic {magic!r} "
                f"(expected {PVVSHD_MAGIC!r}, {PVVSHD_V2_MAGIC!r}, {PVVSHD_V3_MAGIC!r}, or {PVVSHD_V4_MAGIC!r})"
            )

        if nbytes < expected_header_bytes:
            raise ValueError(
                f"{self.path}: invalid shard size {nbytes} for v{expected_version} "
                f"(must be >= {expected_header_bytes})"
            )
        if version != expected_version:
            raise ValueError(
                f"{self.path}: mismatched version {version} for magic {magic!r} (expected {expected_version})"
            )
        if num_sections != expected_sections or record_bytes != expected_record_bytes:
            raise ValueError(
                f"{self.path}: unexpected num_sections={num_sections} (expected {expected_sections}), "
                f"record_bytes={record_bytes} (expected {expected_record_bytes})"
            )

        # Always verify header CRC-32C (1,024 B for v1-v3, 2,048 B for v4; < 15 us).
        hdr_copy = bytearray(self._mv[:expected_header_bytes])
        hdr_copy[124:128] = b"\x00\x00\x00\x00"
        actual_hdr_crc = crc32c(hdr_copy)
        if actual_hdr_crc != header_crc:
            raise ValueError(f"{self.path}: header CRC-32C mismatch ({actual_hdr_crc:#x} != {header_crc:#x})")

        self.format_version: int = expected_version
        self.header_bytes: int = expected_header_bytes
        self.shard_index = shard_index
        self.num_records = num_records
        self.flags = flags
        self.total_residues = total_residues
        self.total_3d_residues = total_3d_residues
        self.total_msa_residues = total_msa_residues
        self.total_apc_edges = total_apc_edges
        self.payload_sha256 = payload_sha256
        self.header_crc32c = header_crc
        self.sections: list[tuple[int, int, int, int]] = []

        for idx in range(expected_sections):
            off, byte_len, sec_crc, elem_size = SECTION_DESC_STRUCT.unpack_from(
                self._mv, 128 + idx * 24
            )
            if off < expected_header_bytes or (off % PVVSHD_SECTION_ALIGN) != 0 or off + byte_len > nbytes:
                raise ValueError(f"{self.path}: section {idx} unaligned or out of bounds ({off}+{byte_len})")
            if verify_checksums:
                with self._mv[off : off + byte_len] as sec_mv:
                    actual_crc = crc32c(sec_mv)
                if actual_crc != sec_crc:
                    raise ValueError(
                        f"{self.path}: section {idx} CRC-32C mismatch ({actual_crc:#x} != {sec_crc:#x})"
                    )
            self.sections.append((off, byte_len, sec_crc, elem_size))

        if verify_checksums:
            with self._mv[expected_header_bytes:] as payload_mv:
                actual_payload_sha = hashlib.sha256(payload_mv).digest()
            if actual_payload_sha != payload_sha256:
                raise ValueError(f"{self.path}: payload_sha256 mismatch")

        # Zero-copy numpy views (`owndata == False`) directly over `self._mmap`.
        def _arr(sec_idx: int, dtype: Any) -> np.ndarray:
            off, byte_len, _, _ = self.sections[sec_idx]
            dt = np.dtype(dtype)
            if byte_len % dt.itemsize != 0:
                raise ValueError(
                    f"{self.path}: section {sec_idx} byte_len={byte_len} not divisible by itemsize={dt.itemsize}"
                )
            buf_off = 0 if byte_len == 0 else off
            return np.frombuffer(self._mmap, dtype=dt, count=byte_len // dt.itemsize, offset=buf_off)

        self.records = _arr(0, record_dtype)
        if len(self.records) != num_records:
            raise ValueError(
                f"{self.path}: records section count {len(self.records)} != header num_records={num_records}"
            )
        self.accession_offsets = _arr(1, "<u4")
        self.accession_bytes = _arr(2, np.uint8)
        self.aa_u8 = _arr(3, np.uint8)
        self.aux_site_flags_u16 = _arr(4, "<u2")
        self.aux_cont_f16 = _arr(5, "<f2").reshape(-1, NUM_AUX_CONT_CHANNELS)
        self.coord_n_ca_c_o_f32 = _arr(6, "<f4").reshape(-1, BACKBONE_COORD_FLOATS)
        self.coord_mask_u8 = _arr(7, np.uint8)
        self.coord_qual_f16 = _arr(8, "<f2")
        self.sec_conf_n_ca_c_o_f32 = _arr(9, "<f4").reshape(-1, BACKBONE_COORD_FLOATS)
        self.sec_conf_mask_u8 = _arr(10, np.uint8)
        self.phylo_shells_u8 = _arr(11, np.uint8).reshape(-1, NUM_AA_CHANNELS)
        self.phylo_tier_scalars_f16 = _arr(12, "<f2").reshape(-1, NUM_TIER_SCALAR_CHANNELS)
        self.deep_aa_target_f16 = _arr(13, "<f2").reshape(-1, NUM_AA_CHANNELS)
        self.phylo_kingdom_rate_f16 = _arr(14, "<f2").reshape(-1, NUM_KINGDOM_RATE_CHANNELS)
        self.homolog_aa_u8 = _arr(15, np.uint8)
        self.apc_mi_row_offsets_u32 = _arr(16, "<u4")
        self.apc_mi_edge_dst_u16 = _arr(17, "<u2")
        self.apc_mi_edge_val_f16 = _arr(18, "<f2")
        self.pvtopo_posteriors_f16 = _arr(19, "<f2").reshape(-1, NUM_PVTOPO_STATES)
        self.dssp_3di_u8 = _arr(20, np.uint8)
        self.hse_up_down_f16 = _arr(21, "<f2").reshape(-1, NUM_HSE_CHANNELS)

        if self.format_version in (PVVSHD_V2_VERSION, PVVSHD_V3_VERSION, PVVSHD_V4_VERSION):
            self.evo_clade_jump_u8: np.ndarray | None = _arr(22, np.uint8).reshape(-1, NUM_AA_CHANNELS)
            self.evo_clade_depth_u8: np.ndarray | None = _arr(23, np.uint8).reshape(-1, NUM_AA_CHANNELS)
            self.indel_hmm_trans_f16: np.ndarray | None = _arr(24, "<f2").reshape(-1, NUM_INDEL_HMM_CHANNELS)
            self.indel_hmm_valid_u8: np.ndarray | None = _arr(25, np.uint8)
            self.indel_ins_aa_u8: np.ndarray | None = _arr(26, np.uint8).reshape(-1, NUM_AA_CHANNELS)
            self.partner_coord_n_ca_c_o_f32: np.ndarray | None = _arr(27, "<f4").reshape(-1, 4, 3)
            self.partner_meta_u32: np.ndarray | None = _arr(28, "<u4")
            self.cofactor_class_mask_u16: np.ndarray | None = _arr(29, "<u2")
            self.cofactor_geom_f16: np.ndarray | None = _arr(30, "<f2").reshape(-1, NUM_COFACTOR_GEOM_CHANNELS)
            self.closure_3d_f16: np.ndarray | None = _arr(31, "<f2").reshape(-1, NUM_CLOSURE_3D_CHANNELS)
            self.indel_ss_class_u8: np.ndarray | None = _arr(32, np.uint8)
        else:
            self.evo_clade_jump_u8 = None
            self.evo_clade_depth_u8 = None
            self.indel_hmm_trans_f16 = None
            self.indel_hmm_valid_u8 = None
            self.indel_ins_aa_u8 = None
            self.partner_coord_n_ca_c_o_f32 = None
            self.partner_meta_u32 = None
            self.cofactor_class_mask_u16 = None
            self.cofactor_geom_f16 = None
            self.closure_3d_f16 = None
            self.indel_ss_class_u8 = None

        if self.format_version in (PVVSHD_V3_VERSION, PVVSHD_V4_VERSION):
            self.evo_gemme_epi_f16: np.ndarray | None = _arr(33, "<f2").reshape(-1, NUM_AA_CHANNELS)
            self.evo_gemme_ind_f16: np.ndarray | None = _arr(34, "<f2").reshape(-1, NUM_AA_CHANNELS)
        else:
            self.evo_gemme_epi_f16 = None
            self.evo_gemme_ind_f16 = None

        if self.format_version == PVVSHD_V4_VERSION:
            self.evo_boltz_loo_b4_f16: np.ndarray | None = _arr(35, "<f2").reshape(-1, NUM_AA_CHANNELS)
            self.evo_boltz_loo_b16_f16: np.ndarray | None = _arr(36, "<f2").reshape(-1, NUM_AA_CHANNELS)
            self.evo_tkf91_indel_f16: np.ndarray | None = _arr(37, "<f2").reshape(-1, NUM_TKF91_INDEL_CHANNELS)
            self.gauss_dca_row_offsets_u32: np.ndarray | None = _arr(38, "<u4")
            self.gauss_dca_edge_dst_u16: np.ndarray | None = _arr(39, "<u2")
            self.gauss_dca_edge_frob_f16: np.ndarray | None = _arr(40, "<f2")
            self.gauss_dca_j_pairs: np.ndarray | None = _arr(41, GAUSS_DCA_J_PAIR_DTYPE)
            self.gnm_dynamics_f16: np.ndarray | None = _arr(42, "<f2").reshape(-1, NUM_GNM_DYNAMICS_CHANNELS)
            self.phys_ddg_f16: np.ndarray | None = _arr(43, "<f2").reshape(-1, NUM_AA_CHANNELS)
        else:
            self.evo_boltz_loo_b4_f16 = None
            self.evo_boltz_loo_b16_f16 = None
            self.evo_tkf91_indel_f16 = None
            self.gauss_dca_row_offsets_u32 = None
            self.gauss_dca_edge_dst_u16 = None
            self.gauss_dca_edge_frob_f16 = None
            self.gauss_dca_j_pairs = None
            self.gnm_dynamics_f16 = None
            self.phys_ddg_f16 = None

    def __len__(self) -> int:
        return int(self.num_records)

    def accession_at(self, idx: int) -> str:
        s = int(self.accession_offsets[idx])
        e = int(self.accession_offsets[idx + 1])
        return bytes(self.accession_bytes[s:e]).decode("utf-8")

    def sample(self, idx: int) -> PvvshdSampleView:
        rec = self.records[idx]
        l_len = int(rec["seq_len"])
        res_off = int(rec["res_offset"])

        c_off = int(rec["coord_offset"])
        if c_off != NO_OFFSET:
            coord = self.coord_n_ca_c_o_f32[c_off : c_off + l_len]
            cmask = self.coord_mask_u8[c_off : c_off + l_len]
            cqual = self.coord_qual_f16[c_off : c_off + l_len]
            dssp_3di = self.dssp_3di_u8[c_off : c_off + l_len]
            hse_ud = self.hse_up_down_f16[c_off : c_off + l_len]
        else:
            coord = cmask = cqual = dssp_3di = hse_ud = None

        sc_off = int(rec["sec_conf_offset"])
        extra = max(0, int(rec["num_conformers"]) - 1)
        if sc_off != NO_OFFSET and extra > 0:
            sec_coord = self.sec_conf_n_ca_c_o_f32[sc_off : sc_off + extra * l_len].reshape(
                extra, l_len, BACKBONE_COORD_FLOATS
            )
            sec_mask = self.sec_conf_mask_u8[sc_off : sc_off + extra * l_len].reshape(extra, l_len)
        else:
            sec_coord = sec_mask = None

        m_off = int(rec["msa_res_offset"])
        if m_off != NO_OFFSET:
            deep_aa = self.deep_aa_target_f16[m_off : m_off + l_len]
            krate = self.phylo_kingdom_rate_f16[m_off : m_off + l_len]
        else:
            deep_aa = krate = None

        h_off = int(rec["homolog_offset"])
        h_cnt = int(rec["homolog_count"])
        if h_off != NO_OFFSET and h_cnt > 0:
            homologs = self.homolog_aa_u8[h_off : h_off + h_cnt * l_len].reshape(h_cnt, l_len)
        else:
            homologs = None

        p_off = int(rec["pvtopo_offset"])
        pvtopo = self.pvtopo_posteriors_f16[p_off : p_off + l_len] if p_off != NO_OFFSET else None

        return PvvshdSampleView(
            accession=self.accession_at(idx),
            record=rec,
            aa_u8=self.aa_u8[res_off : res_off + l_len],
            aux_site_flags_u16=self.aux_site_flags_u16[res_off : res_off + l_len],
            aux_cont_f16=self.aux_cont_f16[res_off : res_off + l_len],
            coord_n_ca_c_o_f32=coord,
            coord_mask_u8=cmask,
            coord_qual_f16=cqual,
            dssp_3di_u8=dssp_3di,
            hse_up_down_f16=hse_ud,
            sec_conf_n_ca_c_o_f32=sec_coord,
            sec_conf_mask_u8=sec_mask,
            deep_aa_target_f16=deep_aa,
            phylo_kingdom_rate_f16=krate,
            homolog_aa_u8=homologs,
            pvtopo_posteriors_f16=pvtopo,
            _shard=self,
        )


class PvvshdCorpus:
    """Multi-shard zero-copy `mmap` corpus indexed by CV fold (`PVVSHD01`, `PVVSHD02`, or `PVVSHD03`)."""

    def __init__(
        self,
        shard_dir: str | Path,
        folds: set[int] | None = None,
        verify_checksums: bool = False,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        manifest_path = self.shard_dir / "manifest.json"
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_version = self.manifest.get("format_version")
        manifest_magic = self.manifest.get("format_magic")
        version_to_magic = {
            PVVSHD_VERSION: PVVSHD_MAGIC.decode("ascii"),
            PVVSHD_V2_VERSION: PVVSHD_V2_MAGIC.decode("ascii"),
            PVVSHD_V3_VERSION: PVVSHD_V3_MAGIC.decode("ascii"),
            PVVSHD_V4_VERSION: PVVSHD_V4_MAGIC.decode("ascii"),
        }
        magic_to_version = {v: k for k, v in version_to_magic.items()}
        expected_version: int | None = None
        if manifest_version is not None:
            expected_version = int(manifest_version)
            if expected_version not in version_to_magic:
                raise ValueError(
                    f"{manifest_path}: unsupported manifest format_version={expected_version}"
                )
        if manifest_magic is not None:
            if manifest_magic not in magic_to_version:
                raise ValueError(f"{manifest_path}: unsupported manifest format_magic={manifest_magic!r}")
            magic_ver = magic_to_version[manifest_magic]
            if expected_version is not None and expected_version != magic_ver:
                raise ValueError(
                    f"{manifest_path}: mismatched manifest format_magic={manifest_magic!r} "
                    f"for format_version={expected_version}"
                )
            expected_version = magic_ver

        self.shards: list[PvvshdShard] = []
        self.index: list[tuple[int, int]] = []
        detected_version: int | None = None
        try:
            for s_idx, entry in enumerate(self.manifest["shards"]):
                shard = PvvshdShard(self.shard_dir / entry["filename"], verify_checksums=verify_checksums)
                if expected_version is not None and shard.format_version != expected_version:
                    shard.close()
                    raise ValueError(
                        f"{self.shard_dir}: shard {entry['filename']!r} format_version={shard.format_version} "
                        f"!= manifest format_version={expected_version}"
                    )
                if detected_version is None:
                    detected_version = shard.format_version
                elif shard.format_version != detected_version:
                    shard.close()
                    raise ValueError(
                        f"{self.shard_dir}: mixed shard format versions in corpus "
                        f"(saw v{detected_version} and v{shard.format_version} in {entry['filename']!r})"
                    )
                self.shards.append(shard)
                if folds is None:
                    self.index.extend((s_idx, r_idx) for r_idx in range(len(shard)))
                else:
                    for r_idx, f_val in enumerate(shard.records["fold_id"].tolist()):
                        if int(f_val) in folds:
                            self.index.append((s_idx, r_idx))
        except Exception:
            self.close()
            raise
        self.format_version: int = (
            detected_version
            if detected_version is not None
            else expected_version
            if expected_version is not None
            else PVVSHD_VERSION
        )

    def close(self) -> None:
        for shard in self.shards:
            shard.close()
        self.shards.clear()

    def __enter__(self) -> PvvshdCorpus:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> PvvshdSampleView:
        s_idx, r_idx = self.index[idx]
        return self.shards[s_idx].sample(r_idx)


class PvvshdTorchDataset:
    """Optional PyTorch-compatible Dataset wrapper (zero hard torch import unless instantiated)."""

    def __init__(self, corpus: PvvshdCorpus) -> None:
        import torch  # noqa: F401

        self._torch = torch
        self.corpus = corpus

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t = self._torch
        s = self.corpus[idx]
        item: dict[str, Any] = {
            "accession": s.accession,
            "fold_id": int(s.record["fold_id"]),
            "stratum": int(s.record["stratum"]),
            "aux_flags": int(s.record["aux_flags"]),
            "aa_u8": t.from_numpy(np.array(s.aa_u8, copy=True)),
            "aux_site_flags_u16": t.from_numpy(np.array(s.aux_site_flags_u16, dtype=np.int32, copy=True)),
            "aux_cont_f16": t.from_numpy(np.array(s.aux_cont_f16, copy=True)),
        }
        if s.coord_n_ca_c_o_f32 is not None:
            item["coord_n_ca_c_o_f32"] = t.from_numpy(np.array(s.coord_n_ca_c_o_f32, copy=True))
            item["coord_mask_u8"] = t.from_numpy(np.array(s.coord_mask_u8, copy=True))
            if s.dssp_3di_u8 is not None:
                item["dssp_3di_u8"] = t.from_numpy(np.array(s.dssp_3di_u8, copy=True))
            if s.hse_up_down_f16 is not None:
                item["hse_up_down_f16"] = t.from_numpy(np.array(s.hse_up_down_f16, copy=True))
        if s.deep_aa_target_f16 is not None:
            item["deep_aa_target_f16"] = t.from_numpy(np.array(s.deep_aa_target_f16, copy=True))
        if s.pvtopo_posteriors_f16 is not None:
            item["pvtopo_posteriors_f16"] = t.from_numpy(np.array(s.pvtopo_posteriors_f16, copy=True))
        if s.indel_hmm_trans_f16 is not None:
            item["indel_hmm_trans_f16"] = t.from_numpy(np.array(s.indel_hmm_trans_f16, copy=True))
        if s.indel_hmm_valid_u8 is not None:
            item["indel_hmm_valid_u8"] = t.from_numpy(np.array(s.indel_hmm_valid_u8, copy=True))
        if s.indel_ins_aa_u8 is not None:
            item["indel_ins_aa_u8"] = t.from_numpy(np.array(s.indel_ins_aa_u8, copy=True))
        if s.partner_coord_n_ca_c_o_f32 is not None:
            item["partner_coord_n_ca_c_o_f32"] = t.from_numpy(np.array(s.partner_coord_n_ca_c_o_f32, copy=True))
        if s.partner_meta_u32 is not None:
            item["partner_meta_u32"] = t.from_numpy(np.array(s.partner_meta_u32, dtype=np.int64, copy=True))
        if s.cofactor_class_mask_u16 is not None:
            item["cofactor_class_mask_u16"] = t.from_numpy(
                np.array(s.cofactor_class_mask_u16, dtype=np.int32, copy=True)
            )
        if s.cofactor_geom_f16 is not None:
            item["cofactor_geom_f16"] = t.from_numpy(np.array(s.cofactor_geom_f16, copy=True))
        if s.closure_3d_f16 is not None:
            item["closure_3d_f16"] = t.from_numpy(np.array(s.closure_3d_f16, copy=True))
        if s.indel_ss_class_u8 is not None:
            item["indel_ss_class_u8"] = t.from_numpy(np.array(s.indel_ss_class_u8, copy=True))
        return item
