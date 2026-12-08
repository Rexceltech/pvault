#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone zero-copy PVVSHD01/PVVSHD02/PVVSHD03/PVVSHD04 shard integrity, numerical, and zero-leakage CV verifier."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vep_train.constants import (
        CofactorPocketBits,
        INDEL_HMM_VALID_KNOWN_MASK,
        INDEL_SS_CA_BRIDGE_VALID_BIT,
        INDEL_SS_CLASS_MAX,
        MAX_PARTNER_RESIDUES,
        MsaDepthTier,
        NO_OFFSET,
        NUM_INDEL_HMM_CHANNELS,
        PVVSHD_MAGIC,
        PVVSHD_SECTION_ALIGN,
        PVVSHD_V2_MAGIC,
        PVVSHD_V2_VERSION,
        PVVSHD_V3_MAGIC,
        PVVSHD_V3_VERSION,
        PVVSHD_V4_MAGIC,
        PVVSHD_V4_VERSION,
        PVVSHD_VERSION,
        ResidueAuxBits,
        UNMAPPED_CLUSTER_ID,
    )
    from vep_train.dataset import PvvshdShard
else:
    from .constants import (
        CofactorPocketBits,
        INDEL_HMM_VALID_KNOWN_MASK,
        INDEL_SS_CA_BRIDGE_VALID_BIT,
        INDEL_SS_CLASS_MAX,
        MAX_PARTNER_RESIDUES,
        MsaDepthTier,
        NO_OFFSET,
        NUM_INDEL_HMM_CHANNELS,
        PVVSHD_MAGIC,
        PVVSHD_SECTION_ALIGN,
        PVVSHD_V2_MAGIC,
        PVVSHD_V2_VERSION,
        PVVSHD_V3_MAGIC,
        PVVSHD_V3_VERSION,
        PVVSHD_V4_MAGIC,
        PVVSHD_V4_VERSION,
        PVVSHD_VERSION,
        ResidueAuxBits,
        UNMAPPED_CLUSTER_ID,
    )
    from .dataset import PvvshdShard


@dataclass
class ShardVerificationSummary:
    shard_dir: str
    shards_verified: int
    total_records: int
    total_residues: int
    total_bytes: int
    zero_copy_owndata_false: bool
    overlap_u30_cid: int
    overlap_sprot_cid: int
    overlap_seq_hash64: int
    overlap_non_hub_cath_h_key: int
    overlap_non_hub_pfam_clan_id: int
    overlap_non_hub_pfam_fam_id: int
    format_version: int = PVVSHD_VERSION


def _check_fold_map(seen: dict[int, int], leaked: set[int], key: int, fold: int) -> None:
    prev = seen.get(key)
    if prev is None:
        seen[key] = fold
    elif prev != fold:
        leaked.add(key)


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _verify_v2_shard_sections(shard: PvvshdShard, shard_path: Path) -> None:
    """Validates all 11 PVVSHD02 extension sections, zero-copy views, and sentinel/range invariants."""
    evo_jump = shard.evo_clade_jump_u8
    evo_depth = shard.evo_clade_depth_u8
    indel_trans = shard.indel_hmm_trans_f16
    indel_valid = shard.indel_hmm_valid_u8
    indel_ins_aa = shard.indel_ins_aa_u8
    partner_coords = shard.partner_coord_n_ca_c_o_f32
    partner_meta = shard.partner_meta_u32
    cofactor_mask = shard.cofactor_class_mask_u16
    cofactor_geom = shard.cofactor_geom_f16
    closure_3d = shard.closure_3d_f16
    indel_ss = shard.indel_ss_class_u8

    v2_arrays = (
        ("evo_clade_jump_u8", evo_jump),
        ("evo_clade_depth_u8", evo_depth),
        ("indel_hmm_trans_f16", indel_trans),
        ("indel_hmm_valid_u8", indel_valid),
        ("indel_ins_aa_u8", indel_ins_aa),
        ("partner_coord_n_ca_c_o_f32", partner_coords),
        ("partner_meta_u32", partner_meta),
        ("cofactor_class_mask_u16", cofactor_mask),
        ("cofactor_geom_f16", cofactor_geom),
        ("closure_3d_f16", closure_3d),
        ("indel_ss_class_u8", indel_ss),
    )
    for name, arr in v2_arrays:
        if arr is None:
            raise ValueError(f"{shard_path}: missing PVVSHD02 section {name}")
        if arr.flags.owndata:
            raise AssertionError(f"{shard_path}: expected zero-copy mmap (owndata == False) for {name}")

    assert evo_jump is not None and evo_depth is not None
    assert indel_trans is not None and indel_valid is not None and indel_ins_aa is not None
    assert partner_coords is not None and partner_meta is not None
    assert cofactor_mask is not None and cofactor_geom is not None
    assert closure_3d is not None and indel_ss is not None

    # Record reserved_v2 bytes must be strictly zeroed on v2/v3 records.
    if (
        shard.records.size > 0
        and shard.records.dtype.names is not None
        and "reserved_v2" in shard.records.dtype.names
        and np.any(shard.records["reserved_v2"] != 0)
    ):
        raise ValueError(f"{shard_path}: non-zero reserved_v2 bytes in PVVSHD02/03 records")

    # Sections #22-#23: evo_clade_jump_u8 == 0 => evo_clade_depth_u8 == 0.
    if evo_jump.shape != evo_depth.shape:
        raise ValueError(f"{shard_path}: evo_clade_jump_u8 shape {evo_jump.shape} != evo_clade_depth_u8 {evo_depth.shape}")
    if evo_jump.size > 0 and np.any((evo_jump == 0) & (evo_depth != 0)):
        raise ValueError(f"{shard_path}: evo_clade_depth_u8 non-zero where evo_clade_jump_u8 == 0")

    # Sections #24-#26: affine Durbin indel HMM transitions, validity mask, and insertion AA simplex.
    msa_rows = len(shard.deep_aa_target_f16)
    if len(indel_trans) != msa_rows or len(indel_valid) != msa_rows or len(indel_ins_aa) != msa_rows:
        raise ValueError(
            f"{shard_path}: indel HMM row counts ({len(indel_trans)}, {len(indel_valid)}, {len(indel_ins_aa)}) "
            f"!= deep_aa_target_f16 rows ({msa_rows})"
        )
    if indel_valid.size > 0 and np.any((indel_valid & (0xFF ^ INDEL_HMM_VALID_KNOWN_MASK)) != 0):
        raise ValueError(f"{shard_path}: indel_hmm_valid_u8 has reserved bits outside 0x0F")
    if indel_trans.size > 0:
        if not np.all(np.isfinite(indel_trans)):
            raise ValueError(f"{shard_path}: non-finite values detected in indel_hmm_trans_f16")
        trans_f32 = indel_trans.astype(np.float32)
        if np.any((trans_f32 < 0.0) | (trans_f32 > 1.0)):
            raise ValueError(f"{shard_path}: indel_hmm_trans_f16 out of [0.0, 1.0]")
        for ch in range(NUM_INDEL_HMM_CHANNELS):
            invalid_ch = (indel_valid & (1 << ch)) == 0
            if np.any(indel_trans[invalid_ch, ch] != 0.0):
                raise ValueError(f"{shard_path}: masked indel_hmm_trans_f16 channel {ch} non-zero")
    if indel_ins_aa.size > 0:
        ins_sums = indel_ins_aa.sum(axis=1, dtype=np.uint32)
        if not np.all((ins_sums == 0) | (ins_sums == 255)):
            raise ValueError(f"{shard_path}: indel_ins_aa_u8 row sum not in {{0, 255}}")

    # Sections #27-#28: BioAssembly 1 partner backbones and packed (chain_id | (orig_res_idx << 16)).
    if len(partner_coords) != len(partner_meta):
        raise ValueError(
            f"{shard_path}: partner_coord_n_ca_c_o_f32 len ({len(partner_coords)}) != partner_meta_u32 ({len(partner_meta)})"
        )
    if partner_coords.size > 0 and not np.all(np.isfinite(partner_coords)):
        raise ValueError(f"{shard_path}: non-finite values detected in partner_coord_n_ca_c_o_f32")
    if partner_meta.size > 0 and np.any((partner_meta & 0xFFFF) < 1):
        raise ValueError(f"{shard_path}: partner_meta_u32 contains chain_id == 0")

    # Sections #29-#32: 3D pocket & sequence-free closure/H-bond tracks aligned to coord_mask_u8.
    n_3d = len(shard.coord_mask_u8)
    if (
        len(cofactor_mask) != n_3d
        or len(cofactor_geom) != n_3d
        or len(closure_3d) != n_3d
        or len(indel_ss) != n_3d
    ):
        raise ValueError(
            f"{shard_path}: PVVSHD02 3D section lengths ({len(cofactor_mask)}, {len(cofactor_geom)}, "
            f"{len(closure_3d)}, {len(indel_ss)}) != coord_mask_u8 ({n_3d})"
        )
    if cofactor_mask.size > 0 and np.any(
        (cofactor_mask & (0xFFFF ^ int(CofactorPocketBits.KNOWN_MASK))) != 0
    ):
        raise ValueError(f"{shard_path}: cofactor_class_mask_u16 has bits outside 0x03FF")
    if cofactor_geom.size > 0:
        if not np.all(np.isfinite(cofactor_geom)):
            raise ValueError(f"{shard_path}: non-finite values detected in cofactor_geom_f16")
        cg_f32 = cofactor_geom.astype(np.float32)
        if np.any((cg_f32 < 0.0) | (cg_f32 > 1.0)):
            raise ValueError(f"{shard_path}: cofactor_geom_f16 out of [0.0, 1.0]")
        zero_cof = cofactor_mask == 0
        if np.any(cofactor_geom[zero_cof] != 0.0):
            raise ValueError(f"{shard_path}: cofactor_geom_f16 non-zero where cofactor_class_mask_u16 == 0")
    if closure_3d.size > 0:
        if not np.all(np.isfinite(closure_3d)):
            raise ValueError(f"{shard_path}: non-finite values detected in closure_3d_f16")
        cl_f32 = closure_3d.astype(np.float32)
        if np.any((cl_f32[:, :2] < 0.0) | (cl_f32[:, :2] > 1.5)):
            raise ValueError(f"{shard_path}: closure_3d_f16 bridge channels [0:2] out of [0.0, 1.5]")
        if np.any((cl_f32[:, 2:] < 0.0) | (cl_f32[:, 2:] > 1.0)):
            raise ValueError(f"{shard_path}: closure_3d_f16 cv/hbond channels [2:5] out of [0.0, 1.0]")
    if indel_ss.size > 0 and np.any((indel_ss & 0x7F) > INDEL_SS_CLASS_MAX):
        raise ValueError(f"{shard_path}: indel_ss_class_u8 low 7 bits > {INDEL_SS_CLASS_MAX}")
    if n_3d > 0:
        unmodeled = shard.coord_mask_u8 == 0
        if np.any(indel_ss[unmodeled] != 0) or np.any(closure_3d[unmodeled] != 0.0):
            raise ValueError(f"{shard_path}: closure_3d_f16 or indel_ss_class_u8 non-zero on unmodeled site")
        no_bridge = (~unmodeled) & ((indel_ss & INDEL_SS_CA_BRIDGE_VALID_BIT) == 0)
        if np.any(closure_3d[no_bridge, :2] != 0.0):
            raise ValueError(f"{shard_path}: closure_3d_f16 bridge channels non-zero when ca_bridge_valid == 0")


def _verify_v3_shard_sections(shard: PvvshdShard, shard_path: Path) -> None:
    """Validates PVVSHD03 sections #33-#34 (`evo_gemme_epi_f16`, `evo_gemme_ind_f16`)."""
    gemme_epi = shard.evo_gemme_epi_f16
    gemme_ind = shard.evo_gemme_ind_f16
    for name, arr in (
        ("evo_gemme_epi_f16", gemme_epi),
        ("evo_gemme_ind_f16", gemme_ind),
    ):
        if arr is None:
            raise ValueError(f"{shard_path}: missing PVVSHD03 section {name}")
        if arr.flags.owndata:
            raise AssertionError(f"{shard_path}: expected zero-copy mmap (owndata == False) for {name}")
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            raise ValueError(f"{shard_path}: non-finite values detected in {name}")

    assert gemme_epi is not None and gemme_ind is not None
    assert shard.evo_clade_jump_u8 is not None
    expected_shape = shard.evo_clade_jump_u8.shape
    if gemme_epi.shape != expected_shape:
        raise ValueError(
            f"{shard_path}: evo_gemme_epi_f16 shape {gemme_epi.shape} != evo_clade_jump_u8 {expected_shape}"
        )
    if gemme_ind.shape != expected_shape:
        raise ValueError(
            f"{shard_path}: evo_gemme_ind_f16 shape {gemme_ind.shape} != evo_clade_jump_u8 {expected_shape}"
        )


def _verify_v4_shard_sections(shard: PvvshdShard, shard_path: Path) -> None:
    """Validates PVVSHD04 sections #35-#43 and reserved_v4 bytes."""
    v4_arrays = (
        ("evo_boltz_loo_b4_f16", shard.evo_boltz_loo_b4_f16),
        ("evo_boltz_loo_b16_f16", shard.evo_boltz_loo_b16_f16),
        ("evo_tkf91_indel_f16", shard.evo_tkf91_indel_f16),
        ("gauss_dca_row_offsets_u32", shard.gauss_dca_row_offsets_u32),
        ("gauss_dca_edge_dst_u16", shard.gauss_dca_edge_dst_u16),
        ("gauss_dca_edge_frob_f16", shard.gauss_dca_edge_frob_f16),
        ("gauss_dca_j_pairs", shard.gauss_dca_j_pairs),
        ("gnm_dynamics_f16", shard.gnm_dynamics_f16),
        ("phys_ddg_f16", shard.phys_ddg_f16),
    )
    for name, arr in v4_arrays:
        if arr is None:
            raise ValueError(f"{shard_path}: missing PVVSHD04 section {name}")
        if arr.flags.owndata:
            raise AssertionError(f"{shard_path}: expected zero-copy mmap (owndata == False) for {name}")
        if name != "gauss_dca_j_pairs" and arr.size > 0 and np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{shard_path}: non-finite values detected in {name}")

    if shard.records.size > 0 and np.any(shard.records["reserved_v4"] != 0):
        raise ValueError(f"{shard_path}: non-zero reserved_v4 bytes in PVVSHD04 records")

    assert shard.evo_clade_jump_u8 is not None
    expected_evo_shape = shard.evo_clade_jump_u8.shape
    assert shard.evo_boltz_loo_b4_f16 is not None and shard.evo_boltz_loo_b16_f16 is not None
    assert shard.evo_tkf91_indel_f16 is not None
    if shard.evo_boltz_loo_b4_f16.shape != expected_evo_shape:
        raise ValueError(
            f"{shard_path}: evo_boltz_loo_b4_f16 shape {shard.evo_boltz_loo_b4_f16.shape} != {expected_evo_shape}"
        )
    if shard.evo_boltz_loo_b16_f16.shape != expected_evo_shape:
        raise ValueError(
            f"{shard_path}: evo_boltz_loo_b16_f16 shape {shard.evo_boltz_loo_b16_f16.shape} != {expected_evo_shape}"
        )
    if shard.evo_tkf91_indel_f16.shape[0] != expected_evo_shape[0]:
        raise ValueError(
            f"{shard_path}: evo_tkf91_indel_f16 rows {shard.evo_tkf91_indel_f16.shape[0]} != {expected_evo_shape[0]}"
        )
    assert shard.gauss_dca_edge_dst_u16 is not None and shard.gauss_dca_edge_frob_f16 is not None
    if len(shard.gauss_dca_edge_dst_u16) != len(shard.gauss_dca_edge_frob_f16):
        raise ValueError(
            f"{shard_path}: gauss_dca_edge_dst_u16 len {len(shard.gauss_dca_edge_dst_u16)} != "
            f"gauss_dca_edge_frob_f16 len {len(shard.gauss_dca_edge_frob_f16)}"
        )
    assert shard.gauss_dca_j_pairs is not None
    if shard.gauss_dca_j_pairs.size > 0:
        if not np.all(np.isfinite(shard.gauss_dca_j_pairs["scale_f16"])):
            raise ValueError(f"{shard_path}: non-finite scale_f16 in gauss_dca_j_pairs")
        if np.any(shard.gauss_dca_j_pairs["src"] >= shard.gauss_dca_j_pairs["dst"]):
            raise ValueError(f"{shard_path}: gauss_dca_j_pairs must satisfy canonical src < dst")
    n_3d = len(shard.coord_mask_u8)
    assert shard.gnm_dynamics_f16 is not None and shard.phys_ddg_f16 is not None
    if len(shard.gnm_dynamics_f16) != n_3d or len(shard.phys_ddg_f16) != n_3d:
        raise ValueError(
            f"{shard_path}: PVVSHD04 3D aux lengths ({len(shard.gnm_dynamics_f16)}, {len(shard.phys_ddg_f16)}) "
            f"!= coord_mask_u8 ({n_3d})"
        )


def _verify_v4_record_offsets(shard: PvvshdShard, shard_path: Path, r_idx: int, rec: np.void) -> None:
    """Validates per-record PVVSHD04 GaussDCA offsets and bounds."""
    l_len = int(rec["seq_len"])
    gdca_row_off = int(rec["gauss_dca_row_offset"])
    gdca_j_off = int(rec["gauss_dca_j_offset"])
    gdca_j_cnt = int(rec["gauss_dca_j_count"])
    if gdca_row_off != NO_OFFSET:
        assert shard.gauss_dca_row_offsets_u32 is not None
        n_dt = int(rec["num_distinct_tiers"])
        need = gdca_row_off + n_dt * (l_len + 1)
        if need > len(shard.gauss_dca_row_offsets_u32):
            raise ValueError(
                f"{shard_path}: record {r_idx} gauss_dca_row_offset={gdca_row_off} out of range "
                f"(need {need}, len {len(shard.gauss_dca_row_offsets_u32)})"
            )
    if gdca_j_cnt == 0:
        if gdca_j_off != NO_OFFSET:
            raise ValueError(
                f"{shard_path}: record {r_idx} gauss_dca_j_count == 0 requires gauss_dca_j_offset == NO_OFFSET"
            )
    else:
        assert shard.gauss_dca_j_pairs is not None
        if gdca_j_off == NO_OFFSET or gdca_j_off + gdca_j_cnt > len(shard.gauss_dca_j_pairs):
            raise ValueError(
                f"{shard_path}: record {r_idx} gauss_dca_j_offset/count ({gdca_j_off}, {gdca_j_cnt}) out of bounds"
            )


def _verify_v2_record_offsets(shard: PvvshdShard, shard_path: Path, r_idx: int, rec: np.void) -> None:
    """Validates per-record PVVSHD02 offsets, bounds, partner_count cap, and partner ordering."""
    l_len = int(rec["seq_len"])
    p_cnt = int(rec["partner_count"])
    p_off = int(rec["partner_offset"])
    if p_cnt > MAX_PARTNER_RESIDUES:
        raise ValueError(f"{shard_path}: record {r_idx} partner_count={p_cnt} > {MAX_PARTNER_RESIDUES}")
    if p_cnt == 0:
        if p_off != NO_OFFSET:
            raise ValueError(
                f"{shard_path}: record {r_idx} partner_count == 0 requires partner_offset == NO_OFFSET"
            )
    else:
        assert shard.partner_meta_u32 is not None and shard.partner_coord_n_ca_c_o_f32 is not None
        if p_off == NO_OFFSET or p_off + p_cnt > len(shard.partner_meta_u32):
            raise ValueError(f"{shard_path}: record {r_idx} partner_offset out of bounds")
        if p_cnt > 1:
            meta_slice = shard.partner_meta_u32[p_off : p_off + p_cnt]
            sort_keys = ((meta_slice & 0xFFFF).astype(np.uint64) << 16) | (meta_slice >> 16).astype(np.uint64)
            if not np.all(sort_keys[:-1] <= sort_keys[1:]):
                raise ValueError(
                    f"{shard_path}: record {r_idx} partner_meta_u32 not ordered by (chain_id, orig_res_idx)"
                )

    m_off = int(rec["msa_res_offset"])
    evo_off = int(rec["evo_tier_res_offset"])
    if m_off == NO_OFFSET:
        if evo_off != NO_OFFSET:
            raise ValueError(f"{shard_path}: record {r_idx} evo_tier_res_offset set without MSA")
    else:
        assert shard.evo_clade_jump_u8 is not None and shard.indel_hmm_valid_u8 is not None
        dt = int(rec["num_distinct_tiers"])
        if evo_off == NO_OFFSET or evo_off + dt * l_len > len(shard.evo_clade_jump_u8):
            raise ValueError(f"{shard_path}: record {r_idx} evo_tier_res_offset out of bounds")
        if m_off + l_len > len(shard.indel_hmm_valid_u8):
            raise ValueError(f"{shard_path}: record {r_idx} msa_res_offset out of bounds for indel HMM")

    c_off = int(rec["coord_offset"])
    if c_off != NO_OFFSET:
        assert shard.cofactor_class_mask_u16 is not None
        if c_off + l_len > len(shard.cofactor_class_mask_u16):
            raise ValueError(f"{shard_path}: record {r_idx} coord_offset out of bounds for PVVSHD02 3D sections")


def _verify_open_shard(
    shard: PvvshdShard,
    shard_path: Path,
    entry: dict,
    hub_clans: set[int],
    hub_fams: set[int],
    hub_cath: set[int],
    seen_u30: dict[int, int],
    seen_sprot: dict[int, int],
    seen_hash: dict[int, int],
    seen_cath: dict[int, int],
    seen_clan: dict[int, int],
    seen_fam: dict[int, int],
    leaked_u30: set[int],
    leaked_sprot: set[int],
    leaked_hash: set[int],
    leaked_cath: set[int],
    leaked_clan: set[int],
    leaked_fam: set[int],
) -> tuple[int, int]:
    if shard.payload_sha256.hex() != entry["payload_sha256_hex"]:
        raise ValueError(f"{shard_path}: payload_sha256_hex mismatch with manifest")

    # Assert zero-copy mmap (`owndata == False`) on every base section array.
    for arr in (
        shard.records,
        shard.accession_offsets,
        shard.accession_bytes,
        shard.aa_u8,
        shard.aux_site_flags_u16,
        shard.aux_cont_f16,
        shard.coord_n_ca_c_o_f32,
        shard.coord_mask_u8,
        shard.coord_qual_f16,
        shard.sec_conf_n_ca_c_o_f32,
        shard.sec_conf_mask_u8,
        shard.phylo_shells_u8,
        shard.phylo_tier_scalars_f16,
        shard.deep_aa_target_f16,
        shard.phylo_kingdom_rate_f16,
        shard.homolog_aa_u8,
        shard.apc_mi_row_offsets_u32,
        shard.apc_mi_edge_dst_u16,
        shard.apc_mi_edge_val_f16,
        shard.pvtopo_posteriors_f16,
        shard.dssp_3di_u8,
        shard.hse_up_down_f16,
    ):
        if arr.flags.owndata:
            raise AssertionError(f"{shard_path}: expected zero-copy mmap (owndata == False)")

    # Assert finite values across all float32 / float16 sections.
    for name, arr in (
        ("aux_cont_f16", shard.aux_cont_f16),
        ("coord_n_ca_c_o_f32", shard.coord_n_ca_c_o_f32),
        ("coord_qual_f16", shard.coord_qual_f16),
        ("sec_conf_n_ca_c_o_f32", shard.sec_conf_n_ca_c_o_f32),
        ("phylo_tier_scalars_f16", shard.phylo_tier_scalars_f16),
        ("deep_aa_target_f16", shard.deep_aa_target_f16),
        ("phylo_kingdom_rate_f16", shard.phylo_kingdom_rate_f16),
        ("apc_mi_edge_val_f16", shard.apc_mi_edge_val_f16),
        ("pvtopo_posteriors_f16", shard.pvtopo_posteriors_f16),
        ("hse_up_down_f16", shard.hse_up_down_f16),
    ):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            raise ValueError(f"{shard_path}: non-finite values detected in {name}")

    # Validate packed DSSP (2-bit) + State3Di-v2 (5-bit in 0..=21, bit 7 == 0) and HSE in [0, 1].
    if shard.dssp_3di_u8.size > 0:
        if np.any((shard.dssp_3di_u8 & 0x80) != 0):
            raise ValueError(f"{shard_path}: dssp_3di_u8 reserved bit 7 non-zero")
        s3di_codes = (shard.dssp_3di_u8 >> 2) & 0x1F
        if np.any(s3di_codes > 21):
            raise ValueError(f"{shard_path}: dssp_3di_u8 state3di code > 21")
    if shard.hse_up_down_f16.size > 0:
        hse_f32 = shard.hse_up_down_f16.astype(np.float32)
        if np.any((hse_f32 < 0.0) | (hse_f32 > 1.0)):
            raise ValueError(f"{shard_path}: hse_up_down_f16 out of [0.0, 1.0]")

    # Vectorized simplex verification on populated shell blocks (`sum == 0` or `255`).
    if shard.phylo_shells_u8.size > 0:
        shell_sums = shard.phylo_shells_u8.sum(axis=1, dtype=np.uint32)
        if not np.all((shell_sums == 0) | (shell_sums == 255)):
            raise ValueError(f"{shard_path}: phylo_shells_u8 simplex sum not in {{0, 255}}")

    # Vectorized PVTOPO01 13-state marginal sum check (`~1.0`).
    if shard.pvtopo_posteriors_f16.size > 0:
        pv_sums = shard.pvtopo_posteriors_f16.astype(np.float32).sum(axis=1)
        if not np.all(np.abs(pv_sums - 1.0) <= 2e-2):
            raise ValueError(f"{shard_path}: pvtopo_posteriors_f16 probability sum out of tolerance")

    is_v2_plus = shard.format_version in (PVVSHD_V2_VERSION, PVVSHD_V3_VERSION, PVVSHD_V4_VERSION)
    is_v3_plus = shard.format_version in (PVVSHD_V3_VERSION, PVVSHD_V4_VERSION)
    is_v4 = shard.format_version == PVVSHD_V4_VERSION
    if is_v2_plus:
        _verify_v2_shard_sections(shard, shard_path)
    if is_v3_plus:
        _verify_v3_shard_sections(shard, shard_path)
    if is_v4:
        _verify_v4_shard_sections(shard, shard_path)

    for r_idx in range(len(shard)):
        rec = shard.records[r_idx]
        fold = int(rec["fold_id"])
        u30 = int(rec["u30_cid"])
        sprot = int(rec["sprot_cid"])
        shash = int(rec["seq_hash64"])
        cath = int(rec["cath_h_key"])
        clan = int(rec["pfam_clan_id"])
        fam = int(rec["pfam_fam_id"])

        if u30 != UNMAPPED_CLUSTER_ID:
            _check_fold_map(seen_u30, leaked_u30, u30, fold)
        if sprot != UNMAPPED_CLUSTER_ID:
            _check_fold_map(seen_sprot, leaked_sprot, sprot, fold)
        _check_fold_map(seen_hash, leaked_hash, shash, fold)
        if cath != 0 and cath not in hub_cath:
            _check_fold_map(seen_cath, leaked_cath, cath, fold)
        if clan != 0 and clan not in hub_clans:
            _check_fold_map(seen_clan, leaked_clan, clan, fold)
        if fam != 0 and fam not in hub_fams:
            _check_fold_map(seen_fam, leaked_fam, fam, fold)

        if is_v2_plus:
            _verify_v2_record_offsets(shard, shard_path, r_idx, rec)
        if is_v4:
            _verify_v4_record_offsets(shard, shard_path, r_idx, rec)

        if r_idx < 64:
            sample = shard.sample(r_idx)
            assert not sample.aa_u8.flags.owndata
            if sample.deep_aa_target_f16 is not None:
                mask = (sample.aux_site_flags_u16 & int(ResidueAuxBits.HAS_MSA_COL)) != 0
                if np.any(mask):
                    sums = sample.deep_aa_target_f16[mask].astype(np.float32).sum(axis=1)
                    if not np.all(np.abs(sums - 1.0) <= 2e-2):
                        raise ValueError(f"{shard_path}: record {r_idx} deep_aa_target_f16 sum drift")
            if int(rec["apc_row_offset"]) != NO_OFFSET:
                csr = sample.apc_mi_csr(MsaDepthTier.FULL)
                assert csr is not None
                assert not csr.row_offsets.flags.owndata
                assert not csr.edge_dst.flags.owndata
                assert not csr.edge_val_f16.flags.owndata
                assert csr.base_offset == int(csr.row_offsets[0])
            if is_v2_plus:
                v2_views = [
                    sample.evo_clade_jump_u8(MsaDepthTier.FULL),
                    sample.evo_clade_depth_u8(MsaDepthTier.FULL),
                    sample.indel_hmm_trans_f16,
                    sample.indel_hmm_valid_u8,
                    sample.indel_ins_aa_u8,
                    sample.partner_coord_n_ca_c_o_f32,
                    sample.partner_meta_u32,
                    sample.cofactor_class_mask_u16,
                    sample.cofactor_geom_f16,
                    sample.closure_3d_f16,
                    sample.indel_ss_class_u8,
                ]
                if is_v3_plus:
                    v2_views.extend(
                        (
                            sample.gemme_epi_wtfree_f16(MsaDepthTier.FULL),
                            sample.gemme_ind_wtfree_f16(MsaDepthTier.FULL),
                        )
                    )
                if is_v4:
                    v2_views.extend(
                        (
                            sample.boltz_loo_b4_f16(MsaDepthTier.FULL),
                            sample.boltz_loo_b16_f16(MsaDepthTier.FULL),
                            sample.tkf91_indel_f16(MsaDepthTier.FULL),
                            sample.gauss_dca_j_pairs,
                            sample.gnm_dynamics_f16,
                            sample.phys_ddg_f16,
                        )
                    )
                    g_csr = sample.gauss_dca_csr(MsaDepthTier.FULL)
                    if g_csr is not None:
                        assert not g_csr.row_offsets.flags.owndata
                        assert not g_csr.edge_dst.flags.owndata
                        assert not g_csr.edge_val_f16.flags.owndata
                for view in v2_views:
                    if view is not None and view.flags.owndata:
                        raise AssertionError(
                            f"{shard_path}: record {r_idx} PVVSHD0{shard.format_version} sample view violated zero-copy (owndata == True)"
                        )

    return len(shard), int(shard.total_residues)


def verify_pvvshd_corpus(shard_dir: str | Path) -> ShardVerificationSummary:
    """Independently verifies every PVVSHD01, PVVSHD02, PVVSHD03, or PVVSHD04 shard sequentially one-by-one."""
    root = Path(shard_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest_version = manifest.get("format_version")
    manifest_magic = manifest.get("format_magic")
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
            raise ValueError(f"{root}: unsupported manifest format_version={expected_version}")
    if manifest_magic is not None:
        if manifest_magic not in magic_to_version:
            raise ValueError(f"{root}: unsupported manifest format_magic={manifest_magic!r}")
        magic_ver = magic_to_version[manifest_magic]
        if expected_version is not None and expected_version != magic_ver:
            raise ValueError(
                f"{root}: manifest format_magic={manifest_magic!r} mismatches format_version={expected_version}"
            )
        expected_version = magic_ver

    hub = manifest.get("hub_cap", {})
    hub_clans = set(int(x) for x in hub.get("hub_capped_pfam_clans", []))
    hub_fams = set(int(x) for x in hub.get("hub_capped_pfam_fams", []))
    hub_cath = set(int(x) for x in hub.get("hub_capped_cath_h_keys", []))

    seen_u30: dict[int, int] = {}
    seen_sprot: dict[int, int] = {}
    seen_hash: dict[int, int] = {}
    seen_cath: dict[int, int] = {}
    seen_clan: dict[int, int] = {}
    seen_fam: dict[int, int] = {}

    leaked_u30: set[int] = set()
    leaked_sprot: set[int] = set()
    leaked_hash: set[int] = set()
    leaked_cath: set[int] = set()
    leaked_clan: set[int] = set()
    leaked_fam: set[int] = set()

    total_records = 0
    total_residues = 0
    total_bytes = 0
    detected_version: int | None = None

    for entry in manifest["shards"]:
        shard_path = root / entry["filename"]
        size = shard_path.stat().st_size
        if size != int(entry["byte_len"]) or (size % PVVSHD_SECTION_ALIGN) != 0:
            raise ValueError(f"{shard_path}: byte_len mismatch ({size} != {entry['byte_len']})")
        actual_full_sha = _sha256_file_stream(shard_path)
        if actual_full_sha != entry["sha256_hex"]:
            raise ValueError(f"{shard_path}: full-file SHA-256 mismatch")

        with PvvshdShard(shard_path, verify_checksums=True) as shard:
            if expected_version is not None and shard.format_version != expected_version:
                raise ValueError(
                    f"{shard_path}: shard format_version={shard.format_version} != manifest format_version={expected_version}"
                )
            if detected_version is None:
                detected_version = shard.format_version
            elif shard.format_version != detected_version:
                raise ValueError(
                    f"{shard_path}: mixed shard format versions in corpus "
                    f"(v{detected_version} vs v{shard.format_version})"
                )
            n_rec, n_res = _verify_open_shard(
                shard,
                shard_path,
                entry,
                hub_clans,
                hub_fams,
                hub_cath,
                seen_u30,
                seen_sprot,
                seen_hash,
                seen_cath,
                seen_clan,
                seen_fam,
                leaked_u30,
                leaked_sprot,
                leaked_hash,
                leaked_cath,
                leaked_clan,
                leaked_fam,
            )
        total_records += n_rec
        total_residues += n_res
        total_bytes += size

    resolved_version = (
        detected_version
        if detected_version is not None
        else expected_version
        if expected_version is not None
        else PVVSHD_VERSION
    )
    summary = ShardVerificationSummary(
        shard_dir=str(root),
        shards_verified=len(manifest["shards"]),
        total_records=total_records,
        total_residues=total_residues,
        total_bytes=total_bytes,
        zero_copy_owndata_false=True,
        overlap_u30_cid=len(leaked_u30),
        overlap_sprot_cid=len(leaked_sprot),
        overlap_seq_hash64=len(leaked_hash),
        overlap_non_hub_cath_h_key=len(leaked_cath),
        overlap_non_hub_pfam_clan_id=len(leaked_clan),
        overlap_non_hub_pfam_fam_id=len(leaked_fam),
        format_version=resolved_version,
    )

    if any(
        x != 0
        for x in (
            summary.overlap_u30_cid,
            summary.overlap_sprot_cid,
            summary.overlap_seq_hash64,
            summary.overlap_non_hub_cath_h_key,
            summary.overlap_non_hub_pfam_clan_id,
            summary.overlap_non_hub_pfam_fam_id,
        )
    ):
        raise ValueError(f"Cross-fold CV leakage detected: {summary}")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify PVVSHD01/PVVSHD02/PVVSHD03/PVVSHD04 multimodal VEP training shards."
    )
    parser.add_argument("shard_dir", type=Path, help="Directory containing manifest.json and shard_*.pvvshd")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)
    summary = verify_pvvshd_corpus(args.shard_dir)
    if args.json:
        print(json.dumps(asdict(summary), indent=2))
    else:
        fmt_label = (
            "PVVSHD04"
            if summary.format_version == PVVSHD_V4_VERSION
            else (
                "PVVSHD03"
                if summary.format_version == PVVSHD_V3_VERSION
                else ("PVVSHD02" if summary.format_version == PVVSHD_V2_VERSION else "PVVSHD01")
            )
        )
        print(
            f"[PASS] {fmt_label} verified: {summary.shards_verified} shards, "
            f"{summary.total_records} clusters, {summary.total_residues} residues, "
            f"{summary.total_bytes / (1024**3):.3f} GiB, "
            f"zero_copy(owndata=False)={summary.zero_copy_owndata_false}, "
            f"leakage=(u30={summary.overlap_u30_cid}, sprot={summary.overlap_sprot_cid}, "
            f"hash={summary.overlap_seq_hash64}, cath={summary.overlap_non_hub_cath_h_key}, "
            f"clan={summary.overlap_non_hub_pfam_clan_id}, fam={summary.overlap_non_hub_pfam_fam_id})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
