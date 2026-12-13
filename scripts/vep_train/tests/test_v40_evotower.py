# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive unit & parity tests for PVVSHD04, EvoTowerV4, Struct3dTowerV3 (80D), WA-1/2/4/5a Muon+WSD, PVVEP07, 3-Pillar Fusion, and S2 indels."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any
import unittest

import numpy as np
import torch

from vep_train.constants import (
    AuxPresenceFlags,
    GAUSS_DCA_J_PAIR_DTYPE,
    MAX_HOMOLOGS_V4,
    MsaDepthTier,
    MsaSupervisionPolicy,
    NO_OFFSET,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_CLOSURE_3D_CHANNELS,
    NUM_COFACTOR_GEOM_CHANNELS,
    NUM_GNM_DYNAMICS_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    NUM_TKF91_INDEL_CHANNELS,
    PVVEP07_HEADER_BYTES,
    PVVEP07_INDEL_MODE_HYBRID_S2,
    PVVEP07_INDEL_MODE_PURE_POTTS,
    PVVEP07_MAGIC,
    PVVEP07_MAX_FILE_BYTES,
    PVVEP07_STRUCT3D_BASE_NODE_DIM,
    PVVEP07_STRUCT3D_NODE_IN_DIM,
    PVVEP07_VERSION,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_V4_HEADER_BYTES,
    PVVSHD_V4_MAGIC,
    PVVSHD_V4_NUM_SECTIONS,
    PVVSHD_V4_RECORD_BYTES,
    PVVSHD_V4_VERSION,
    RAW_VEP_RECORD_V4_DTYPE,
    ResidueAuxBits,
    SECTION_NAMES_V4,
    StructureModality,
    UNKNOWN_OR_GAP_AA_U8,
    VepCorpusStratum,
    apply_boltz_wt_gamma0_numpy,
    compute_yang_gamma4_rates_numpy,
    crc32c,
    encode_struct3d_v3_gnm_block_numpy,
)
from vep_train.dataset import PvvshdCorpus, PvvshdShard
from vep_train.eval_disjoint_dev import evaluate_disjoint_dev
from vep_train.export_pvvep import (
    MmapPvvep07Model,
    Pvvep07Header,
    compute_pvvep07_afdb_packing_c3d_numpy,
    compute_pvvep07_fusion_weights_numpy,
    export_pvvep07_binary,
    numpy_fuse_pvvep07_multi_mutant,
    numpy_infer_pvvep07_evo,
    numpy_infer_pvvep07_struct3d,
    numpy_pvvep07_fuse_3d_pillar,
    numpy_pvvep07_fuse_msa_pillar,
    numpy_pvvep07_fuse_towers,
    numpy_pvvep07_multi_mutant_delta_e,
    numpy_pvvep07_row_centered_rms,
    numpy_pvvep07_single_mutant_delta_e,
    numpy_pvvep07_tower_rms_scale,
    score_pvvep07_indel_edit_numpy,
)
from vep_train.features import ModalityDropoutConfig, TokenBatchConfig
from vep_train.model_v2 import (
    EVO_V4_EDGE_IN_DIM,
    EVO_V4_MSA_ALL_DIM,
    EVO_V4_NODE_IN_DIM,
    EVO_V4_SKIP_GATE_IN_DIM,
    EvoTowerV4,
    EvoTowerV4Config,
    IndependentTowerKind,
    STRUCT3D_V3_BASE_NODE_DIM,
    STRUCT3D_V3_MODEL_ARCH,
    STRUCT3D_V3_NODE_IN_DIM,
    Struct3dTowerV2,
    Struct3dTowerV2Config,
    Struct3dTowerV3,
    Struct3dTowerV3Config,
    V2LossWeights,
    _SymExpmGamma4MatvecFn,
    _YangGamma4RatesFn,
    _build_blosum62_ctmc_init,
    _build_ctmc_offdiag_buffers,
    _build_ctmc_pi_and_m,
    build_evo_v4_sample_numpy,
    build_struct3d_v2_sample_numpy,
    collate_evo_v4_batch,
    collate_evo_v4_packed,
    collate_struct3d_v2_batch,
    compute_evo_v4_losses,
    compute_v2_tower_losses,
    count_v2_parameters,
)
from vep_train.train_v2 import (
    MuonWithAdamW,
    V2TokenBudgetBatchSampler,
    V2TrainConfig,
    _effective_dropout_cfg_for_model,
    build_wsd_scheduler,
    partition_params_for_muon,
    run_v2_smoke_step,
    train_v2_model,
)
from vep_train.verify_shards import verify_pvvshd_corpus


def _align64(n: int) -> int:
    return (n + PVVSHD_SECTION_ALIGN - 1) & ~(PVVSHD_SECTION_ALIGN - 1)


def _write_synthetic_pvvshd04_corpus(
    out_dir: Path,
    *,
    specs: list[tuple[str, int, int, float]] | None = None,
    seed: int = 20260404,
) -> Path:
    """Writes a strictly valid 64B-aligned 44-section PVVSHD04 shard + manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    if specs is None:
        # (accession, seq_len, fold_id, n_eff_full)
        specs = [
            ("P00001", 22, 0, 512.0),
            ("P00002", 30, 0, 256.0),
            ("P00003", 26, 2, 128.0),
            ("P00004", 24, 1, 320.0),
        ]

    n_rec = len(specs)
    records = np.zeros((n_rec,), dtype=RAW_VEP_RECORD_V4_DTYPE)
    acc_offsets: list[int] = [0]
    acc_bytes = bytearray()

    aa_list: list[np.ndarray] = []
    aux_sf_list: list[np.ndarray] = []
    aux_cont_list: list[np.ndarray] = []
    coords_list: list[np.ndarray] = []
    cmask_list: list[np.ndarray] = []
    cqual_list: list[np.ndarray] = []
    dssp_list: list[np.ndarray] = []
    hse_list: list[np.ndarray] = []
    pvtopo_list: list[np.ndarray] = []
    deep_aa_list: list[np.ndarray] = []
    krate_list: list[np.ndarray] = []
    shells_list: list[np.ndarray] = []
    tscalars_list: list[np.ndarray] = []
    hom_list: list[np.ndarray] = []
    apc_rows: list[int] = []
    apc_dsts: list[int] = []
    apc_vals: list[float] = []
    cjump_list: list[np.ndarray] = []
    cdepth_list: list[np.ndarray] = []
    ihmm_t_list: list[np.ndarray] = []
    ihmm_v_list: list[np.ndarray] = []
    iins_list: list[np.ndarray] = []
    cof_mask_list: list[np.ndarray] = []
    cof_geom_list: list[np.ndarray] = []
    clos_list: list[np.ndarray] = []
    iss_list: list[np.ndarray] = []
    gepi_list: list[np.ndarray] = []
    gind_list: list[np.ndarray] = []
    b4_list: list[np.ndarray] = []
    b16_list: list[np.ndarray] = []
    tkf_list: list[np.ndarray] = []
    gdca_rows: list[int] = []
    gdca_dsts: list[int] = []
    gdca_vals: list[float] = []
    gdca_jpairs_list: list[np.ndarray] = []
    gnm_list: list[np.ndarray] = []
    pddg_list: list[np.ndarray] = []

    res_cursor = 0
    msa_cursor = 0
    shell_cursor = 0
    tscalar_cursor = 0
    evo_cursor = 0
    hom_cursor = 0
    gdca_j_cursor = 0

    for idx, (acc, seq_len, fold_id, neff_full) in enumerate(specs):
        b_acc = acc.encode("ascii")
        acc_bytes.extend(b_acc)
        acc_offsets.append(len(acc_bytes))

        rec = records[idx]
        rec["seq_len"] = seq_len
        rec["num_conformers"] = 1
        rec["homolog_count"] = 12  # > 8 to test K_sub=8 without-replacement sampling
        rec["num_distinct_tiers"] = 1
        rec["stratum"] = int(VepCorpusStratum.AFDB_SWISSPROT)
        rec["modality"] = int(StructureModality.ALPHAFOLD)
        rec["fold_id"] = fold_id
        rec["msa_source"] = 1
        rec["aux_flags"] = int(
            AuxPresenceFlags.HAS_3D_COORDS
            | AuxPresenceFlags.HAS_MSA
            | AuxPresenceFlags.HAS_HOMOLOGS
            | AuxPresenceFlags.HAS_3D_GEOM_TRACKS
            | AuxPresenceFlags.HAS_CLADE_JUMP
            | AuxPresenceFlags.HAS_INDEL_HMM
            | AuxPresenceFlags.HAS_GEMME_WTFREE
            | AuxPresenceFlags.HAS_BOLTZ_LOO
            | AuxPresenceFlags.HAS_TKF91_INDEL
            | AuxPresenceFlags.HAS_GAUSS_DCA
            | AuxPresenceFlags.HAS_GNM_DYNAMICS
            | AuxPresenceFlags.HAS_PHYS_DDG
            | AuxPresenceFlags.PVTOPO_V2
            | AuxPresenceFlags.PHYLO_KINGDOM_RATE
            | AuxPresenceFlags.BIOASSEMBLY_INTERFACE
            | AuxPresenceFlags.BIOLIP2_LIGAND_METAL
            | AuxPresenceFlags.SPROT_ACTIVE_SITE
            | AuxPresenceFlags.CONFORMER_RMSF
            | AuxPresenceFlags.NORM_BFACTOR
        )
        rec["u30_cid"] = 1000 + idx
        rec["sprot_cid"] = 2000 + idx
        rec["seq_hash64"] = 9000 + idx
        rec["res_offset"] = res_cursor
        rec["coord_offset"] = res_cursor
        rec["sec_conf_offset"] = NO_OFFSET
        rec["msa_res_offset"] = msa_cursor
        rec["shell_block_offset"] = shell_cursor
        rec["tier_scalar_offset"] = tscalar_cursor
        rec["homolog_offset"] = hom_cursor
        rec["apc_row_offset"] = len(apc_rows)
        rec["pvtopo_offset"] = res_cursor
        rec["partner_offset"] = NO_OFFSET
        rec["partner_count"] = 0
        rec["evo_tier_res_offset"] = evo_cursor
        rec["gauss_dca_row_offset"] = len(gdca_rows)
        rec["gauss_dca_j_offset"] = gdca_j_cursor

        rec["tier_dedup_map"] = np.array([0, 0, 0], dtype=np.uint8)
        rec["n_eff_tier_f16"] = np.array([neff_full, neff_full, neff_full], dtype=np.float16)
        rec["shell_present_mask"] = np.uint16(0b11111)  # all 5 shells present in distinct tier 0
        sh_neffs = np.array([1.2, 2.0, 3.0, 4.0, math.log1p(neff_full)], dtype=np.float16)
        rec["shell_log1p_neff_v4_f16"][:5] = sh_neffs
        rec["shell_log1p_neff_f16"][:3] = sh_neffs[:3]

        aa = rng.integers(0, 20, size=seq_len, dtype=np.uint8)
        aa_list.append(aa)
        sf = np.full(
            seq_len,
            int(ResidueAuxBits.HAS_MSA_COL | ResidueAuxBits.RMSF_VALID | ResidueAuxBits.BFACTOR_VALID),
            dtype=np.uint16,
        )
        sf[0] |= int(ResidueAuxBits.BIOASSEMBLY_INTERFACE | ResidueAuxBits.SPROT_ACT_SITE)
        sf[1] |= int(ResidueAuxBits.BIOLIP2_LIGAND)
        aux_sf_list.append(sf)
        aux_cont_list.append(rng.normal(0.0, 0.3, size=(seq_len, 4)).astype(np.float16))

        # Simple helical C-alpha coordinates for valid 3D geometry
        t = np.arange(seq_len, dtype=np.float32)
        ca = np.stack([2.3 * np.cos(t * 1.7), 2.3 * np.sin(t * 1.7), 1.5 * t], axis=-1)
        coords = np.stack([ca + np.array([-1.2, 0.2, -0.3]), ca, ca + np.array([1.2, -0.1, 0.3]), ca + np.array([1.5, 0.9, 0.5])], axis=1).astype(np.float32)
        coords_list.append(coords)
        cmask_list.append(np.ones(seq_len, dtype=np.uint8))
        cqual_list.append(np.full(seq_len, 90.0, dtype=np.float16))
        dssp_list.append(np.full(seq_len, 1 | (2 << 2), dtype=np.uint8))
        hse_list.append(np.full((seq_len, 2), 0.5, dtype=np.float16))

        pv = np.zeros((seq_len, 13), dtype=np.float16)
        pv[:, 0] = np.float16(1.0)
        pvtopo_list.append(pv)

        p_deep = rng.dirichlet(np.ones(20), size=seq_len).astype(np.float32)
        deep_aa_list.append(p_deep.astype(np.float16))
        krate_list.append(rng.normal(0.0, 0.5, size=(seq_len, 2)).astype(np.float16))

        # 5 shells for distinct tier 0
        for _sh in range(NUM_PHYLO_SHELLS_V4):
            probs = rng.dirichlet(np.ones(20), size=seq_len)
            q = np.floor(probs * 255.0).astype(np.int64)
            rem = 255 - q.sum(axis=1)
            q[np.arange(seq_len), np.argmax(probs, axis=1)] += rem
            shells_list.append(q.astype(np.uint8))
        shell_cursor += NUM_PHYLO_SHELLS_V4 * seq_len

        ts = np.zeros((seq_len, 4), dtype=np.float16)
        ts[:, 0] = np.float16(0.7)  # t_jet
        ts[:, 1] = np.float16(0.4)  # ent
        ts[:, 2] = np.float16(0.05)  # gap_frac
        ts[:, 3] = np.float16(0.9)
        tscalars_list.append(ts)
        tscalar_cursor += seq_len

        hom_seqs = rng.integers(0, 20, size=(12, seq_len), dtype=np.uint8)
        hom_list.append(hom_seqs.reshape(-1))
        hom_cursor += 12 * seq_len

        # APC-MI & GaussDCA symmetric edges (pairs i, i+8)
        apc_rows.append(len(apc_dsts))
        gdca_rows.append(len(gdca_dsts))
        jpairs_rec: list[Any] = []
        for i in range(seq_len):
            for j in (i - 8, i + 8):
                if 0 <= j < seq_len:
                    apc_dsts.append(j)
                    apc_vals.append(0.35)
                    gdca_dsts.append(j)
                    gdca_vals.append(0.65)
            apc_rows.append(len(apc_dsts))
            gdca_rows.append(len(gdca_dsts))
            if i + 8 < seq_len:
                j_blk = rng.normal(0.0, 0.3, size=(20, 20)).astype(np.float32)
                j_blk -= j_blk.mean(axis=-1, keepdims=True)
                j_blk -= j_blk.mean(axis=-2, keepdims=True)
                max_abs = float(np.max(np.abs(j_blk)))
                j_i8 = np.clip(np.round(j_blk / max(max_abs, 1e-6) * 127.0), -127, 127).astype(np.int8)
                jp = np.zeros((), dtype=GAUSS_DCA_J_PAIR_DTYPE)
                jp["src"] = np.uint16(i)
                jp["dst"] = np.uint16(i + 8)
                jp["scale_f16"] = np.float16(max_abs)
                jp["pad"] = np.uint16(0)
                jp["j_i8"] = j_i8.reshape(-1)
                jpairs_rec.append(jp)
        if jpairs_rec:
            rec["gauss_dca_j_count"] = len(jpairs_rec)
            gdca_jpairs_list.append(np.stack(jpairs_rec, axis=0))
            gdca_j_cursor += len(jpairs_rec)
        else:
            rec["gauss_dca_j_offset"] = NO_OFFSET
            rec["gauss_dca_j_count"] = 0

        cjump_list.append(rng.integers(1, 200, size=(seq_len, 20), dtype=np.uint8))
        cdepth_list.append(rng.integers(1, 200, size=(seq_len, 20), dtype=np.uint8))
        ihmm_t_list.append(np.full((seq_len, NUM_INDEL_HMM_CHANNELS), 0.1, dtype=np.float16))
        ihmm_v_list.append(np.full(seq_len, 0x0F, dtype=np.uint8))
        ins_q = np.zeros((seq_len, 20), dtype=np.uint8)
        ins_q[:, 0] = 255
        iins_list.append(ins_q)

        cof_mask_list.append(np.zeros(seq_len, dtype=np.uint16))
        cof_geom_list.append(np.zeros((seq_len, NUM_COFACTOR_GEOM_CHANNELS), dtype=np.float16))
        clos_list.append(np.zeros((seq_len, NUM_CLOSURE_3D_CHANNELS), dtype=np.float16))
        iss_list.append(np.zeros(seq_len, dtype=np.uint8))

        gepi_list.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        gind_list.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        b4_list.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        b16_list.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        tkf_list.append(rng.uniform(0.0, 1.0, size=(seq_len, NUM_TKF91_INDEL_CHANNELS)).astype(np.float16))
        gnm_list.append(rng.normal(0.0, 1.0, size=(seq_len, NUM_GNM_DYNAMICS_CHANNELS)).astype(np.float16))
        pddg_list.append(rng.normal(0.0, 1.5, size=(seq_len, 20)).astype(np.float16))

        res_cursor += seq_len
        msa_cursor += seq_len
        evo_cursor += seq_len

    # Assemble 44 sections in exact SECTION_NAMES_V4 order
    sec_payloads: list[tuple[bytes, int]] = [
        (records.tobytes(), PVVSHD_V4_RECORD_BYTES),  # 0 records
        (np.asarray(acc_offsets, dtype="<u4").tobytes(), 4),  # 1 accession_offsets_u32
        (bytes(acc_bytes), 1),  # 2 accession_bytes_utf8
        (np.concatenate(aa_list).astype(np.uint8).tobytes(), 1),  # 3 aa_u8
        (np.concatenate(aux_sf_list).astype("<u2").tobytes(), 2),  # 4 aux_site_flags_u16
        (np.concatenate(aux_cont_list, axis=0).astype("<f2").tobytes(), 2),  # 5 aux_cont_f16
        (np.concatenate(coords_list, axis=0).astype("<f4").tobytes(), 4),  # 6 coord_n_ca_c_o_f32
        (np.concatenate(cmask_list).astype(np.uint8).tobytes(), 1),  # 7 coord_mask_u8
        (np.concatenate(cqual_list).astype("<f2").tobytes(), 2),  # 8 coord_qual_f16
        (b"", 4),  # 9 sec_conf_n_ca_c_o_f32
        (b"", 1),  # 10 sec_conf_mask_u8
        (np.concatenate(shells_list, axis=0).astype(np.uint8).tobytes(), 1),  # 11 phylo_shells_u8
        (np.concatenate(tscalars_list, axis=0).astype("<f2").tobytes(), 2),  # 12 phylo_tier_scalars_f16
        (np.concatenate(deep_aa_list, axis=0).astype("<f2").tobytes(), 2),  # 13 deep_aa_target_f16
        (np.concatenate(krate_list, axis=0).astype("<f2").tobytes(), 2),  # 14 phylo_kingdom_rate_f16
        (np.concatenate(hom_list).astype(np.uint8).tobytes(), 1),  # 15 homolog_aa_u8
        (np.asarray(apc_rows, dtype="<u4").tobytes(), 4),  # 16 apc_mi_row_offsets_u32
        (np.asarray(apc_dsts, dtype="<u2").tobytes(), 2),  # 17 apc_mi_edge_dst_u16
        (np.asarray(apc_vals, dtype="<f2").tobytes(), 2),  # 18 apc_mi_edge_val_f16
        (np.concatenate(pvtopo_list, axis=0).astype("<f2").tobytes(), 2),  # 19 pvtopo_posteriors_f16
        (np.concatenate(dssp_list).astype(np.uint8).tobytes(), 1),  # 20 dssp_3di_u8
        (np.concatenate(hse_list, axis=0).astype("<f2").tobytes(), 2),  # 21 hse_up_down_f16
        (np.concatenate(cjump_list, axis=0).astype(np.uint8).tobytes(), 1),  # 22 evo_clade_jump_u8
        (np.concatenate(cdepth_list, axis=0).astype(np.uint8).tobytes(), 1),  # 23 evo_clade_depth_u8
        (np.concatenate(ihmm_t_list, axis=0).astype("<f2").tobytes(), 2),  # 24 indel_hmm_trans_f16
        (np.concatenate(ihmm_v_list).astype(np.uint8).tobytes(), 1),  # 25 indel_hmm_valid_u8
        (np.concatenate(iins_list, axis=0).astype(np.uint8).tobytes(), 1),  # 26 indel_ins_aa_u8
        (b"", 4),  # 27 partner_coord_n_ca_c_o_f32
        (b"", 4),  # 28 partner_meta_u32
        (np.concatenate(cof_mask_list).astype("<u2").tobytes(), 2),  # 29 cofactor_class_mask_u16
        (np.concatenate(cof_geom_list, axis=0).astype("<f2").tobytes(), 2),  # 30 cofactor_geom_f16
        (np.concatenate(clos_list, axis=0).astype("<f2").tobytes(), 2),  # 31 closure_3d_f16
        (np.concatenate(iss_list).astype(np.uint8).tobytes(), 1),  # 32 indel_ss_class_u8
        (np.concatenate(gepi_list, axis=0).astype("<f2").tobytes(), 2),  # 33 evo_gemme_epi_f16
        (np.concatenate(gind_list, axis=0).astype("<f2").tobytes(), 2),  # 34 evo_gemme_ind_f16
        (np.concatenate(b4_list, axis=0).astype("<f2").tobytes(), 2),  # 35 evo_boltz_loo_b4_f16
        (np.concatenate(b16_list, axis=0).astype("<f2").tobytes(), 2),  # 36 evo_boltz_loo_b16_f16
        (np.concatenate(tkf_list, axis=0).astype("<f2").tobytes(), 2),  # 37 evo_tkf91_indel_f16
        (np.asarray(gdca_rows, dtype="<u4").tobytes(), 4),  # 38 gauss_dca_row_offsets_u32
        (np.asarray(gdca_dsts, dtype="<u2").tobytes(), 2),  # 39 gauss_dca_edge_dst_u16
        (np.asarray(gdca_vals, dtype="<f2").tobytes(), 2),  # 40 gauss_dca_edge_frob_f16
        (np.concatenate(gdca_jpairs_list, axis=0).tobytes() if gdca_jpairs_list else b"", 408),  # 41 gauss_dca_j_pairs
        (np.concatenate(gnm_list, axis=0).astype("<f2").tobytes(), 2),  # 42 gnm_dynamics_f16
        (np.concatenate(pddg_list, axis=0).astype("<f2").tobytes(), 2),  # 43 phys_ddg_f16
    ]
    assert len(sec_payloads) == PVVSHD_V4_NUM_SECTIONS

    payload = bytearray()
    sec_descs = bytearray()
    for raw_bytes, elem_sz in sec_payloads:
        off = PVVSHD_V4_HEADER_BYTES + len(payload)
        blen = len(raw_bytes)
        sec_crc = crc32c(raw_bytes)
        sec_descs.extend(struct.pack("<QQII", off, blen, sec_crc, elem_sz))
        payload.extend(raw_bytes)
        pad = _align64(blen) - blen
        if pad:
            payload.extend(b"\x00" * pad)

    payload_sha = hashlib.sha256(payload).digest()
    hdr_prefix = struct.pack(
        "<8sIIIIIIQQQQ32s28sI",
        PVVSHD_V4_MAGIC,
        PVVSHD_V4_VERSION,
        0,
        n_rec,
        PVVSHD_V4_NUM_SECTIONS,
        0,
        PVVSHD_V4_RECORD_BYTES,
        res_cursor,
        res_cursor,
        msa_cursor,
        len(apc_dsts),
        payload_sha,
        b"\x00" * 28,
        0,
    )
    hdr_zero = hdr_prefix + bytes(sec_descs) + (b"\x00" * 864)
    assert len(hdr_zero) == PVVSHD_V4_HEADER_BYTES
    h_crc = crc32c(hdr_zero)
    hdr_final = hdr_zero[:124] + struct.pack("<I", h_crc) + hdr_zero[128:]

    shard_path = out_dir / "shard_0000.pvvshd"
    full_bytes = hdr_final + bytes(payload)
    shard_path.write_bytes(full_bytes)

    manifest = {
        "format_version": PVVSHD_V4_VERSION,
        "format_magic": PVVSHD_V4_MAGIC.decode("ascii"),
        "shards": [
            {
                "filename": shard_path.name,
                "byte_len": len(full_bytes),
                "sha256_hex": hashlib.sha256(full_bytes).hexdigest(),
                "payload_sha256_hex": payload_sha.hex(),
                "num_records": n_rec,
                "total_residues": res_cursor,
            }
        ],
        "hub_cap": {},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


class TestV40AndV50Pvvep07(unittest.TestCase):
    def test_pvvshd04_roundtrip_zero_copy_and_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shard_dir = _write_synthetic_pvvshd04_corpus(tmp_path / "pvvshd04")
            summary = verify_pvvshd_corpus(shard_dir)
            assert summary.format_version == PVVSHD_V4_VERSION
            assert summary.total_records == 4
            assert summary.zero_copy_owndata_false is True

            with PvvshdCorpus(shard_dir, verify_checksums=True) as corpus:
                assert corpus.format_version == PVVSHD_V4_VERSION
                s0 = corpus[0]
                assert s0.num_phylo_shells == NUM_PHYLO_SHELLS_V4
                assert s0.boltz_loo_b4_f16(MsaDepthTier.FULL) is not None
                assert not s0.boltz_loo_b4_f16(MsaDepthTier.FULL).flags.owndata
                assert s0.tkf91_indel_f16(MsaDepthTier.FULL) is not None
                assert s0.gauss_dca_csr(MsaDepthTier.FULL) is not None
                assert s0.gauss_dca_j_pairs is not None and len(s0.gauss_dca_j_pairs) > 0
                assert s0.gnm_dynamics_f16 is not None and s0.gnm_dynamics_f16.shape == (22, 3)
                assert s0.phys_ddg_f16 is not None and s0.phys_ddg_f16.shape == (22, 20)

                cfg = EvoTowerV4Config.for_hidden_dim(32, num_layers=2, use_gauss_dca_skip=True)
                rng = np.random.Generator(np.random.PCG64(7))
                rec = build_evo_v4_sample_numpy(
                    s0,
                    is_training=True,
                    model_cfg=cfg,
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.25),
                    rng=rng,
                    homolog_k_sub=8,
                    decoupled_masking=False,
                )
                assert rec.node_feat.shape == (22, EVO_V4_NODE_IN_DIM)
                assert rec.homolog_aa_u8.shape == (8, 22)
                assert rec.gdca_j.shape[0] > 0
                # Verify atomic [0..232) masking & preserved [232..238) positional channels
                assert bool(rec.msa_col_masked.any())
                assert np.all(rec.node_feat[rec.msa_col_masked, :EVO_V4_MSA_ALL_DIM] == 0.0)
                assert np.any(rec.node_feat[rec.msa_col_masked, EVO_V4_MSA_ALL_DIM:] != 0.0)

    def test_evo_v4_packed_vs_padded_forward_and_grad_parity(self) -> None:
        for use_gauss_dca_skip in (False, True):
            with self.subTest(use_gauss_dca_skip=use_gauss_dca_skip), tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                shard_dir = _write_synthetic_pvvshd04_corpus(tmp_path / f"shd_gdca_{int(use_gauss_dca_skip)}")
                cfg = EvoTowerV4Config.for_hidden_dim(
                    32,
                    num_layers=2,
                    dropout=0.0,
                    j_low_rank=8,
                    hopfield_rank=8,
                    use_gauss_dca_skip=use_gauss_dca_skip,
                    use_priv3d_aux=True,
                )
                items = []
                with PvvshdCorpus(shard_dir) as corpus:
                    for i in range(3):
                        rng = np.random.Generator(np.random.PCG64(100 + i))
                        items.append(
                            build_evo_v4_sample_numpy(
                                corpus[i],
                                is_training=True,
                                model_cfg=cfg,
                                dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.15),
                                rng=rng,
                                homolog_k_sub=4,
                                decoupled_masking=False,
                            )
                        )

                b_pad = collate_evo_v4_batch(items)
                b_pck = collate_evo_v4_packed(items, pad_multiple=256)
                assert b_pck["node_feat"].shape[0] % 256 == 0
                assert int(b_pck["res_mask"].sum().item()) == sum(it.seq_len for it in items)

                torch.manual_seed(1234)
                m_pad = EvoTowerV4(cfg)
                m_pck = EvoTowerV4(cfg)
                m_pck.load_state_dict(m_pad.state_dict())
                m_pad.train()
                m_pck.train()

                out_pad = m_pad(b_pad, return_aux=True, materialize_dense_j=True)
                out_pck = m_pck(b_pck, return_aux=True, materialize_dense_j=True)

                cur = 0
                for b_idx, it in enumerate(items):
                    lq = it.seq_len
                    assert torch.max(torch.abs(out_pad.h_i[b_idx, :lq] - out_pck.h_i[cur : cur + lq])).item() < 1.0e-5
                    assert torch.max(torch.abs(out_pad.J_ij[b_idx, :lq] - out_pck.J_ij[cur : cur + lq])).item() < 1.0e-5
                    assert torch.max(torch.abs(out_pad.hopfield_w[b_idx, :lq] - out_pck.hopfield_w[cur : cur + lq])).item() < 1.0e-5
                    assert torch.max(torch.abs(out_pad.hopfield_gamma_eff[b_idx] - out_pck.hopfield_gamma_eff[b_idx])).item() < 1.0e-6
                    assert torch.max(torch.abs(out_pad.indel_hmm_logits[b_idx, :lq] - out_pck.indel_hmm_logits[cur : cur + lq])).item() < 1.0e-5
                    assert torch.max(torch.abs(out_pad.ins_aa_logits[b_idx, :lq] - out_pck.ins_aa_logits[cur : cur + lq])).item() < 1.0e-5
                    for ak in out_pad.aux:
                        assert torch.max(torch.abs(out_pad.aux[ak][b_idx, :lq] - out_pck.aux[ak][cur : cur + lq])).item() < 1.0e-5
                    cur += lq

                lw = V2LossWeights(
                    w_potts_wt=0.0,
                    wt_label_smoothing=0.0,
                    w_homolog_nll=1.0,
                    w_deep_msa_kl=0.5,
                    w_indel_hmm=0.25,
                    w_ins_aa=0.15,
                    w_gauge_l2=1.0e-3,
                    w_h_gnn_l2=1.0e-3,
                    msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
                    w_aux_interface=0.10,
                    w_aux_func_sites=0.15,
                    w_aux_dynamics=0.10,
                    w_aux_pvtopo=0.1,
                    w_aux_phylo_rate=0.05,
                    w_aux_burial_hse=0.2,
                    w_aux_dssp_ss=0.1,
                    w_aux_gnm_dynamics=0.1,
                    w_aux_phys_ddg=0.1,
                )
                bd_pad = compute_evo_v4_losses(out_pad, b_pad, lw, decoupled_masking=False)
                bd_pck = compute_evo_v4_losses(out_pck, b_pck, lw, decoupled_masking=False)
                assert abs(float(bd_pad.total.item()) - float(bd_pck.total.item())) < 1.0e-5

                bd_pad.total.backward()
                bd_pck.total.backward()
                for (n1, p1), (n2, p2) in zip(m_pad.named_parameters(), m_pck.named_parameters()):
                    assert n1 == n2
                    if p1.grad is None and p2.grad is None:
                        continue
                    assert p1.grad is not None and p2.grad is not None, f"Grad None mismatch on {n1}"
                    diff = float(torch.max(torch.abs(p1.grad - p2.grad)).item())
                    assert diff < 1.0e-5, f"Packed vs padded grad drift on {n1}: {diff}"

                # Verify WA-2 dead-WT skip: mutating aa_u8 changes EvoTowerV4 loss by EXACT 0.0!
                b_pck_wt_mut = dict(b_pck)
                b_pck_wt_mut["aa_u8"] = (b_pck["aa_u8"] + 7) % 20
                m_pck.zero_grad(set_to_none=True)
                out_mut = m_pck(b_pck_wt_mut, return_aux=True, materialize_dense_j=False)
                bd_mut = compute_evo_v4_losses(out_mut, b_pck_wt_mut, lw, decoupled_masking=False)
                self.assertAlmostEqual(float(bd_mut.total.item()), float(bd_pck.total.item()), delta=1.0e-7)

    def test_evo_v4_packed_torch_compile_zero_recompile_on_varying_num_proteins(self) -> None:
        """INV-V40-PACKED-PARITY-8: varying num_proteins under torch.compile(dynamic=True) must not thrash."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            specs = [(f"P0000{i}", 20 + 2 * i, 0, 256.0) for i in range(1, 7)]
            shard_dir = _write_synthetic_pvvshd04_corpus(tmp_path / "shd_compile", specs=specs)
            cfg = EvoTowerV4Config.for_hidden_dim(
                32,
                num_layers=2,
                dropout=0.0,
                j_low_rank=8,
                hopfield_rank=8,
                use_gauss_dca_skip=True,
                use_priv3d_aux=True,
            )
            items = []
            with PvvshdCorpus(shard_dir) as corpus:
                for i in range(len(specs)):
                    rng = np.random.Generator(np.random.PCG64(700 + i))
                    items.append(
                        build_evo_v4_sample_numpy(
                            corpus[i],
                            is_training=True,
                            model_cfg=cfg,
                            dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.15),
                            rng=rng,
                            homolog_k_sub=4,
                            decoupled_masking=False,
                        )
                    )

            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            model = EvoTowerV4(cfg)
            model.train()
            compiled = torch.compile(model, backend="eager", dynamic=True)

            frame_counts: list[int] = []
            for n_b in (2, 3, 4, 5, 6):
                b_pck = collate_evo_v4_packed(items[:n_b], pad_multiple=256)
                out = compiled(b_pck, return_aux=True, materialize_dense_j=False)
                assert torch.all(torch.isfinite(out.h_i))
                assert torch.all(torch.isfinite(out.hopfield_w))
                frame_counts.append(int(torch._dynamo.utils.counters["stats"]["unique_graphs"]))
            assert frame_counts[1] == frame_counts[0], f"Dynamo recompiled on B=3: {frame_counts}"
            assert frame_counts[2] == frame_counts[0], f"Dynamo recompiled on B=4: {frame_counts}"
            assert frame_counts[3] == frame_counts[0], f"Dynamo recompiled on B=5: {frame_counts}"
            assert frame_counts[4] == frame_counts[0], f"Dynamo recompiled on B=6: {frame_counts}"

    def test_evo_v4_gnm_log1p_stiffness_fragment_mask_and_val_probe_full_tier(self) -> None:
        """R2 regression: GNM fast_stiffness >10 must not saturate, zero fragments must have 0 grad, and val probe stays FULL."""
        from vep_train.model_v2 import TowerV2Outputs
        from vep_train.train_v2 import EpochSampleIndex, V2TowerShardDataset, scan_v2_corpus_metadata

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shard_dir = _write_synthetic_pvvshd04_corpus(tmp_path / "shd_r2")
            cfg = EvoTowerV4Config.for_hidden_dim(32, num_layers=2, dropout=0.0, use_priv3d_aux=True)
            with PvvshdCorpus(shard_dir) as corpus:
                item = build_evo_v4_sample_numpy(
                    corpus[0],
                    is_training=True,
                    model_cfg=cfg,
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.0),
                    rng=np.random.Generator(np.random.PCG64(42)),
                    homolog_k_sub=4,
                    decoupled_masking=False,
                )
            item.gnm_dynamics_target[:, 0] = 0.8
            item.gnm_dynamics_target[:, 1] = 12.0
            item.gnm_dynamics_target[:, 2] = 0.4
            item.gnm_dynamics_target[-1] = 0.0
            item.coord_mask_3d[:] = True

            b_lo = collate_evo_v4_batch([item])
            b_hi = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_lo.items()}
            b_hi["gnm_dynamics_target"][0, :-1, 1] = 24.0

            n_pairs = int(b_lo["pair_mask"].shape[0])
            gnm_pred = torch.zeros((1, item.seq_len, 3), dtype=torch.float32, requires_grad=True)
            out = TowerV2Outputs(
                h_i=torch.zeros((1, item.seq_len, 20)),
                J_ij=None,
                indel_hmm_logits=torch.zeros((1, item.seq_len, 4)),
                ins_aa_logits=torch.zeros((1, item.seq_len, 20)),
                aux={"gnm_dynamics_pred": gnm_pred},
                h_gnn=torch.zeros((1, item.seq_len, 20)),
                h_skip=torch.zeros((1, item.seq_len, 20)),
                j_u_dc=torch.zeros((20, 8)),
                j_c_p=torch.zeros((n_pairs, 8, 8)),
                j_c_p_unshrunk=torch.zeros((n_pairs, 8, 8)),
                hopfield_w=torch.zeros((1, item.seq_len, 20, 8)),
                hopfield_gamma_eff=torch.zeros((1, 8)),
                is_packed=False,
            )
            lw = V2LossWeights(
                w_potts_wt=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=0.0,
                w_indel_hmm=0.0,
                w_ins_aa=0.0,
                w_gauge_l2=0.0,
                w_h_gnn_l2=0.0,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
                w_aux_burial_hse=0.0,
                w_aux_dssp_ss=0.0,
                w_aux_gnm_dynamics=1.0,
                w_aux_phys_ddg=0.0,
            )
            bd_lo = compute_evo_v4_losses(out, b_lo, lw, decoupled_masking=False)
            bd_lo.total.backward()
            assert gnm_pred.grad is not None
            assert float(torch.max(torch.abs(gnm_pred.grad[0, -1])).item()) == 0.0
            assert float(torch.max(torch.abs(gnm_pred.grad[0, 0])).item()) > 0.0

            bd_hi = compute_evo_v4_losses(out, b_hi, lw, decoupled_masking=False)
            assert float(bd_hi.aux_gnm_dynamics.item()) > float(bd_lo.aux_gnm_dynamics.item()) + 0.05

            shard_files, metas = scan_v2_corpus_metadata(
                shard_dir,
                tower_kind=IndependentTowerKind.EVO_V4,
                folds={0, 1, 2},
            )
            ds = V2TowerShardDataset(
                shard_dir=shard_dir,
                shard_files=shard_files,
                metas=metas,
                tower_kind=IndependentTowerKind.EVO_V4,
                model_cfg=cfg,
                dropout_cfg=ModalityDropoutConfig(),
                is_training=False,
                eval_msa_col_mask_prob=0.25,
                base_seed=1234,
            )
            try:
                any_masked = False
                for idx in range(len(ds)):
                    rec = ds[EpochSampleIndex(idx, 0)]
                    assert rec.is_superres_tier is False, "Validation probe downgraded to thinned tier!"
                    if bool(rec.msa_col_masked.any()):
                        any_masked = True
                assert any_masked, "Validation probe failed to mask any columns"
            finally:
                ds.close()

    def test_discrete_gamma4_ctmc_conservation_and_gradcheck(self) -> None:
        for alpha in (0.15, 0.5, 1.0, 2.5, 40.0):
            rates = compute_yang_gamma4_rates_numpy(alpha)
            assert rates.shape == (4,)
            assert np.all(rates > 0.0)
            assert np.all(np.diff(rates) > 0.0)
            assert abs(float(rates.mean()) - 1.0) < 1.0e-12

        r_exp = compute_yang_gamma4_rates_numpy(1.0)
        b_exact = [0.0, -math.log(0.75), -math.log(0.50), -math.log(0.25)]
        c_exact = [0.0] + [1.0 - (1.0 + x) * math.exp(-x) for x in b_exact[1:]] + [1.0]
        expected_exp = np.array([4.0 * (c_exact[q + 1] - c_exact[q]) for q in range(4)], dtype=np.float64)
        assert float(np.max(np.abs(r_exp - expected_exp))) < 1.0e-12

        pi_init, s_init = _build_blosum62_ctmc_init()
        off_idx, off_mask = _build_ctmc_offdiag_buffers()
        pi, m_mat = _build_ctmc_pi_and_m(pi_init, s_init, off_idx, off_mask)
        rng = np.random.Generator(np.random.PCG64(99))
        p_in = torch.tensor(rng.dirichlet(np.ones(20), size=5), dtype=torch.float64)
        t_in = torch.tensor([0.01, 0.2, 0.8, 1.5, 4.0], dtype=torch.float64, requires_grad=True)
        alpha_t = torch.tensor(0.85, dtype=torch.float64, requires_grad=True)

        rates_t = _YangGamma4RatesFn.apply(alpha_t)
        pi64 = pi.to(torch.float64)
        x_in = (p_in * torch.rsqrt(pi64)).requires_grad_(True)
        m64 = m_mat.to(torch.float64).detach().requires_grad_(True)
        y = _SymExpmGamma4MatvecFn.apply(x_in, m64, t_in, rates_t)
        p_out = y * torch.sqrt(pi64)
        assert float(torch.min(p_out).item()) >= -1.0e-7
        assert float(torch.max(torch.abs(p_out.sum(dim=-1) - 1.0)).item()) < 1.0e-6

        assert torch.autograd.gradcheck(
            lambda a: _YangGamma4RatesFn.apply(a),
            (torch.tensor(0.9, dtype=torch.float64, requires_grad=True),),
            eps=1.0e-5,
            atol=1.0e-5,
        )
        m64_neg = (m64 - 0.1 * torch.eye(NUM_AA_CHANNELS, dtype=torch.float64)).detach().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda x_, m_, t_, r_: _SymExpmGamma4MatvecFn.apply(x_, m_, t_, r_),
            (
                x_in[:2].detach().requires_grad_(True),
                m64_neg,
                t_in[:2].detach().requires_grad_(True),
                rates_t.detach().requires_grad_(True),
            ),
            eps=1.0e-6,
            atol=1.0e-5,
        )
        q_orth, _ = torch.linalg.qr(torch.tensor(rng.normal(size=(20, 20)), dtype=torch.float64))
        deg_eigs = torch.tensor(
            [-0.2, -0.2, -0.5, -0.5, -0.8, -1.0, -1.0, -1.3, -1.5, -1.8, -2.0, -2.0, -2.4, -2.7, -3.0, -3.3, -3.6, -4.0, -4.5, -5.0],
            dtype=torch.float64,
        )
        m64_deg = (q_orth @ torch.diag(deg_eigs) @ q_orth.T).detach().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda x_, m_, t_, r_: _SymExpmGamma4MatvecFn.apply(x_, m_, t_, r_),
            (
                x_in[:2].detach().requires_grad_(True),
                m64_deg,
                t_in[:2].detach().requires_grad_(True),
                rates_t.detach().requires_grad_(True),
            ),
            eps=1.0e-6,
            atol=1.0e-5,
        )

    def test_pvvep07_export_size_zero_aux_offsets_parity_and_corruption(self) -> None:
        for use_gauss_dca_skip in (False, True):
            with self.subTest(use_gauss_dca_skip=use_gauss_dca_skip), tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                torch.manual_seed(5050 + int(use_gauss_dca_skip))
                from vep_train.evo_v5 import EVO_V5_MODEL_ARCH, EvoTowerV5, EvoTowerV5Config

                s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(128, num_layers=4, dropout=0.0)
                assert s3d_cfg.node_in_dim == PVVEP07_STRUCT3D_NODE_IN_DIM == 80
                assert s3d_cfg.base_node_dim == PVVEP07_STRUCT3D_BASE_NODE_DIM == 71
                assert s3d_cfg.model_arch == STRUCT3D_V3_MODEL_ARCH
                evo_cfg = EvoTowerV5Config.for_hidden_dim(
                    128,
                    num_layers=4,
                    k_neighbors=24,
                    dropout=0.0,
                    j_low_rank=16,
                    hopfield_rank=8,
                    use_gauss_dca_skip=use_gauss_dca_skip,
                    use_priv3d_aux=True,
                )
                assert evo_cfg.edge_in_dim == 75
                s3d_m = Struct3dTowerV3(s3d_cfg)
                evo_m = EvoTowerV5(evo_cfg)

                # Confirm inference param counts exclude ALL aux heads (incl. head_aux_phys_ddg!)
                s3d_counts = count_v2_parameters(s3d_m)
                evo_counts = count_v2_parameters(evo_m)
                assert s3d_counts["aux_params"] > 0
                assert s3d_counts["inference_params"] == 2_225_660 + 4 * 128 + 2  # +2,048 B GNM + 2 RM-184 H-bond weights
                assert evo_counts["aux_params"] > 0

                s3d_ckpt = tmp_path / "s3d_v3.pt"
                evo_ckpt = tmp_path / f"evo_v5_gdca_{int(use_gauss_dca_skip)}.pt"
                torch.save(
                    {"model_arch": STRUCT3D_V3_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()},
                    s3d_ckpt,
                )
                torch.save(
                    {"model_arch": EVO_V5_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": evo_m.state_dict()},
                    evo_ckpt,
                )

                out_bin = tmp_path / f"pvvep07_arm_{'B' if use_gauss_dca_skip else 'A'}.pvvep"
                meta = export_pvvep07_binary(
                    struct3d_checkpoints=[s3d_ckpt],
                    evo_checkpoints=[evo_ckpt],
                    out_path=out_bin,
                    fusion_gemme_alpha_max=0.35,
                    fusion_gemme_neff_mid=24.0,
                    fusion_gemme_gap_power=1.5,
                    fusion_phys_ddg_alpha=0.20,
                    fusion_msa_ic_floor=0.25,
                    fusion_afdb_pack_k=4.0,
                    default_indel_mode="hybrid",
                    parity_tol=5.0e-5,
                    auto_synthetic_verify=True,
                )
                assert meta["format"] == "PVVEP07"
                assert meta["version"] == PVVEP07_VERSION == 7
                assert meta["s3d_node_in_dim"] == 80
                assert meta["evo_edge_in_dim"] == 75
                assert meta["evo_j_low_rank"] == 16
                assert meta["file_bytes"] <= PVVEP07_MAX_FILE_BYTES
                assert meta["s3d_aux_exported"] == 0
                assert meta["evo_aux_exported"] == 0
                assert meta["evo_use_gauss_dca_skip"] is use_gauss_dca_skip
                assert meta["parity"]["evo_v5"]["max_abs_delta_e_diff"] < 5.0e-5
                assert meta["parity"]["struct3d"]["max_abs_h_diff"] < 5.0e-5
                assert meta["parity"]["struct3d"]["max_abs_j_diff"] < 5.0e-5

                # Exact byte-offset audit of [332..360) and [360..512) matching Rust RawPvvep07Header
                raw = bytearray(out_bin.read_bytes())
                assert len(raw[:PVVEP07_HEADER_BYTES]) == 512
                assert raw[0:8] == PVVEP07_MAGIC
                assert struct.unpack_from("<I", raw, 8)[0] == 7
                f_gemme, f_nmid, f_gpow, f_pddg, f_ic, f_pack, d_indel = struct.unpack_from("<6fI", raw, 332)
                self.assertAlmostEqual(f_gemme, 0.35, places=6)
                self.assertAlmostEqual(f_nmid, 24.0, places=6)
                self.assertAlmostEqual(f_gpow, 1.5, places=6)
                self.assertAlmostEqual(f_pddg, 0.20, places=6)
                self.assertAlmostEqual(f_ic, 0.25, places=6)
                self.assertAlmostEqual(f_pack, 4.0, places=6)
                self.assertEqual(d_indel, PVVEP07_INDEL_MODE_HYBRID_S2)
                assert all(b == 0 for b in raw[360:512])

                with MmapPvvep07Model(out_bin, verify_checksums=True) as mm:
                    assert mm.header.has_struct3d and mm.header.has_evo
                    assert mm.header.s3d_node_in_dim == 80
                    for k in mm.evo_members[0].tensors:
                        assert (not k.startswith("aux_")) and (not k.startswith("head_aux_"))
                    for k in mm.s3d_members[0].tensors:
                        assert (not k.startswith("aux_")) and (not k.startswith("head_aux_"))

                # Fail-closed header corruption tests
                # 1. Non-zero byte in [360..512)
                raw_bad_res = bytearray(raw)
                raw_bad_res[PVVEP07_HEADER_BYTES - 1] ^= 0x01
                with self.assertRaises(ValueError):
                    Pvvep07Header.unpack_and_validate(raw_bad_res)

                # 2. default_indel_mode == 2 (UnifiedMdi) is valid; >= 3 fails closed (with recomputed header CRC)
                raw_uni_mode = bytearray(raw[:PVVEP07_HEADER_BYTES])
                struct.pack_into("<I", raw_uni_mode, 356, 2)
                hc_u = crc32c(bytes(raw_uni_mode[:68]) + bytes(raw_uni_mode[72:]))
                struct.pack_into("<I", raw_uni_mode, 68, hc_u)
                hdr_u = Pvvep07Header.unpack_and_validate(raw_uni_mode)
                self.assertEqual(hdr_u.default_indel_mode, 2)

                raw_bad_mode = bytearray(raw[:PVVEP07_HEADER_BYTES])
                struct.pack_into("<I", raw_bad_mode, 356, 3)
                hc = crc32c(bytes(raw_bad_mode[:68]) + bytes(raw_bad_mode[72:]))
                struct.pack_into("<I", raw_bad_mode, 68, hc)
                with self.assertRaisesRegex(ValueError, "default_indel_mode"):
                    Pvvep07Header.unpack_and_validate(raw_bad_mode)

                # 3. Invalid fusion_gemme_neff_mid <= 0
                raw_bad_nmid = bytearray(raw[:PVVEP07_HEADER_BYTES])
                struct.pack_into("<f", raw_bad_nmid, 336, 0.0)
                hc2 = crc32c(bytes(raw_bad_nmid[:68]) + bytes(raw_bad_nmid[72:]))
                struct.pack_into("<I", raw_bad_nmid, 68, hc2)
                with self.assertRaisesRegex(ValueError, "fusion_gemme_neff_mid"):
                    Pvvep07Header.unpack_and_validate(raw_bad_nmid)

                # 4. Payload CRC-32C / SHA-256 corruption
                bad_payload_p = tmp_path / "corrupt.pvvep"
                raw_bad_p = bytearray(raw)
                raw_bad_p[PVVEP07_HEADER_BYTES + 16] ^= 0xFF
                bad_payload_p.write_bytes(raw_bad_p)
                with self.assertRaisesRegex(ValueError, "CRC-32C"):
                    MmapPvvep07Model(bad_payload_p, verify_checksums=True)

    def test_struct3d_v3_80d_wt_invariance_gnm_parity_and_phys_ddg_aux(self) -> None:
        """INV-V50-FORMAT-1 & INV-V50-WTFREE-2: exact 80D GNM parity, WT-invariance, and SmoothL1 phys_ddg aux."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shard_dir = _write_synthetic_pvvshd04_corpus(tmp_path / "shd_s3d_v3")
            cfg = Struct3dTowerV3Config.for_hidden_dim(32, num_layers=2, dropout=0.0)
            assert cfg.node_in_dim == 80 and cfg.base_node_dim == 71

            # 1. Exact pinned [67..71) GNM transform checks (finite, clamping, log1p, fragment/NaN/unmodeled/flag=False)
            raw_gnm = np.array(
                [
                    [1.5, 15.0, 0.8],  # normal valid site (stiffness > 10 must log1p, not clamp raw!)
                    [25.0, 1.0e6, -2.0],  # upper/lower clamp bounds [0, 10]
                    [0.5, 0.0, 0.3],  # stiffness <= 0 -> abstaining fragment -> [0,0,0,0]
                    [float("nan"), 4.0, 0.5],  # NaN -> [0,0,0,0]
                    [0.7, 5.0, 0.4],  # unmodeled coord_mask=False -> [0,0,0,0]
                ],
                dtype=np.float32,
            )
            cm = np.array([True, True, True, True, False], dtype=np.bool_)
            blk = encode_struct3d_v3_gnm_block_numpy(raw_gnm, cm, has_gnm_flag=True)
            assert blk.shape == (5, 4) and blk.dtype == np.float32
            self.assertAlmostEqual(float(blk[0, 0]), 1.5, places=6)
            self.assertAlmostEqual(float(blk[0, 1]), math.log1p(15.0), places=5)
            self.assertAlmostEqual(float(blk[0, 2]), 0.8, places=6)
            self.assertEqual(float(blk[0, 3]), 1.0)
            self.assertEqual(float(blk[1, 0]), 10.0)
            self.assertEqual(float(blk[1, 1]), 10.0)
            self.assertEqual(float(blk[1, 2]), 0.0)
            self.assertEqual(float(blk[1, 3]), 1.0)
            assert np.all(blk[2] == 0.0)
            assert np.all(blk[3] == 0.0)
            assert np.all(blk[4] == 0.0)
            # Flag disabled -> all zero
            blk_off = encode_struct3d_v3_gnm_block_numpy(raw_gnm, cm, has_gnm_flag=False)
            assert np.all(blk_off == 0.0)

            # 2. PyTorch <-> NumPy raw-input GNM parity + WT-invariance (`INV-V50-WTFREE-2`)
            with PvvshdCorpus(shard_dir) as corpus:
                s0 = corpus[0]
                rec = build_struct3d_v2_sample_numpy(
                    s0,
                    is_training=False,
                    model_cfg=cfg,
                    dropout_cfg=ModalityDropoutConfig(),
                    partner_dropout_prob=0.0,
                    pocket_dropout_prob=0.0,
                )
                raw_gnm_s0 = np.array(s0.gnm_dynamics_f16, dtype=np.float32, copy=True)

            assert rec.base_node_feat.shape == (rec.query_len + rec.partner_len, 71)
            assert rec.phys_ddg_target is not None and rec.phys_ddg_target.shape == (rec.query_len, 20)

            torch.manual_seed(101)
            m = Struct3dTowerV3(cfg)
            m.eval()
            batch = collate_struct3d_v2_batch([rec])
            batch_wt_mut = dict(batch)
            batch_wt_mut["aa_u8"] = (batch["aa_u8"] + 11) % 20
            batch_wt_mut["phys_ddg_target"] = batch["phys_ddg_target"] * -3.5 + 7.0
            with torch.no_grad():
                out_a = m(batch, return_aux=False)
                out_b = m(batch_wt_mut, return_aux=False)
            # Mutating wt_aa AND phys_ddg_target MUST change inference outputs by EXACT 0.0!
            assert float(torch.max(torch.abs(out_a.h_i - out_b.h_i)).item()) == 0.0
            assert float(torch.max(torch.abs(out_a.J_ij - out_b.J_ij)).item()) == 0.0
            assert float(torch.max(torch.abs(out_a.indel_hmm_logits - out_b.indel_hmm_logits)).item()) == 0.0
            assert float(torch.max(torch.abs(out_a.ins_aa_logits - out_b.ins_aa_logits)).item()) == 0.0

            # Export to PVVEP07 and verify raw-input GNM (67D base + raw_gnm_dynamics) matches PyTorch < 5e-5!
            ckpt_p = tmp_path / "s3d_v3_only.pt"
            torch.save(
                {"model_arch": STRUCT3D_V3_MODEL_ARCH, "model_config": cfg.to_dict(), "model_state_dict": m.state_dict()},
                ckpt_p,
            )
            bin_p = tmp_path / "s3d_v3_only.pvvep"
            export_pvvep07_binary(struct3d_checkpoints=[ckpt_p], out_path=bin_p, parity_tol=5.0e-5)
            with MmapPvvep07Model(bin_p, verify_checksums=True) as mm:
                h_np, j_np, hmm_np, ins_np = numpy_infer_pvvep07_struct3d(
                    mm,
                    base_node_feat=rec.base_node_feat[:, :67],
                    coord_n_ca_c_o=rec.coord_n_ca_c_o,
                    coord_mask=rec.coord_mask,
                    torsion_pair_contig=rec.torsion_pair_contig,
                    query_len=rec.query_len,
                    nbr_idx=rec.nbr_idx,
                    edge_mask=rec.edge_mask,
                    has_3d_edge=rec.has_3d_edge,
                    rev_edge_slot=rec.rev_edge_slot,
                    same_chain=rec.same_chain,
                    raw_gnm_dynamics=raw_gnm_s0,
                    has_gnm_flag=True,
                )
            assert float(np.max(np.abs(out_a.h_i[0, : rec.query_len].numpy() - h_np))) < 5.0e-5
            assert float(np.max(np.abs(out_a.J_ij[0, : rec.query_len].numpy() - j_np))) < 5.0e-5
            assert float(np.max(np.abs(out_a.indel_hmm_logits[0, : rec.query_len].numpy() - hmm_np))) < 5.0e-5
            assert float(np.max(np.abs(out_a.ins_aa_logits[0, : rec.query_len].numpy() - ins_np))) < 5.0e-5

            # 3. head_aux_phys_ddg SmoothL1 supervision & HAS_PHYS_DDG masking
            m.train()
            m.zero_grad(set_to_none=True)
            out_tr = m(batch, return_aux=True)
            assert "phys_ddg_pred" in out_tr.aux
            lw_phys = V2LossWeights(
                w_potts_wt=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=0.0,
                w_indel_hmm=0.0,
                w_ins_aa=0.0,
                w_gauge_l2=0.0,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
                w_aux_phys_ddg=0.5,
            )
            bd = compute_v2_tower_losses(out_tr, batch, lw_phys, tower_kind=IndependentTowerKind.STRUCT_3D)
            assert bd.aux_phys_ddg is not None and float(bd.aux_phys_ddg.item()) > 0.0
            bd.total.backward()
            assert m.head_aux_phys_ddg.weight.grad is not None
            assert float(torch.max(torch.abs(m.head_aux_phys_ddg.weight.grad)).item()) > 0.0

            # When HAS_PHYS_DDG flag is cleared, loss and grad on head_aux_phys_ddg are exact 0.0
            m.zero_grad(set_to_none=True)
            batch_no_phys = dict(batch)
            batch_no_phys["aux_flags"] = batch["aux_flags"] & (~int(AuxPresenceFlags.HAS_PHYS_DDG))
            out_tr2 = m(batch_no_phys, return_aux=True)
            bd_off = compute_v2_tower_losses(out_tr2, batch_no_phys, lw_phys, tower_kind=IndependentTowerKind.STRUCT_3D)
            assert bd_off.aux_phys_ddg is not None and float(bd_off.aux_phys_ddg.item()) == 0.0

    def test_struct3d_v3_gpu_coord_jitter_and_smoke_step_muon_wsd(self) -> None:
        """INV-V50-TRAIN-4: GPU coordinate jitter train-only, unmodeled zeroing, CPU noise disable, Muon+WSD smoke-step."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shard_dir = _write_synthetic_pvvshd04_corpus(
                tmp_path / "shd_jitter",
                specs=[
                    ("P00001", 32, 0, 256.0),
                    ("P00002", 28, 0, 128.0),
                    ("P00003", 24, 1, 512.0),
                ],
            )
            cfg = Struct3dTowerV3Config.for_hidden_dim(
                32,
                num_layers=2,
                dropout=0.0,
                gpu_coord_noise_min=0.05,
                gpu_coord_noise_max=0.35,
            )
            with PvvshdCorpus(shard_dir) as corpus:
                rec = build_struct3d_v2_sample_numpy(
                    corpus[0],
                    is_training=False,
                    model_cfg=cfg,
                    dropout_cfg=ModalityDropoutConfig(),
                    partner_dropout_prob=0.0,
                    pocket_dropout_prob=0.0,
                )
            batch = collate_struct3d_v2_batch([rec])
            # Mark last 2 residues unmodeled to verify unmodeled coordinates stay exact 0.0 under GPU jitter
            batch["coord_mask"][0, -2:] = False
            batch["coord_n_ca_c_o"][0, -2:] = 0.0

            torch.manual_seed(77)
            m = Struct3dTowerV3(cfg)

            # 1. eval() mode -> exact 0.0 diff across repeated calls despite gpu_coord_noise_max=0.35!
            m.eval()
            with torch.no_grad():
                o1 = m(batch, return_aux=False)
                o2 = m(batch, return_aux=False)
            assert float(torch.max(torch.abs(o1.h_i - o2.h_i)).item()) == 0.0
            assert float(torch.max(torch.abs(o1.J_ij - o2.J_ij)).item()) == 0.0

            # 2. train() mode -> non-zero jitter on modeled residues, while all-unmodeled stays exact 0.0!
            m.train()
            with torch.no_grad():
                t1 = m(batch, return_aux=False)
                t2 = m(batch, return_aux=False)
            assert float(torch.max(torch.abs(t1.h_i - t2.h_i)).item()) > 1.0e-4
            # If coord_mask is completely False, jittered coords are all zeros -> deterministic identical outputs
            batch_unmod = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            batch_unmod["coord_mask"][:] = False
            batch_unmod["coord_n_ca_c_o"][:] = 0.0
            with torch.no_grad():
                u1 = m(batch_unmod, return_aux=False)
                u2 = m(batch_unmod, return_aux=False)
            assert float(torch.max(torch.abs(u1.h_i - u2.h_i)).item()) == 0.0

            # 3. CPU coord noise automatically forced to 0.0 when GPU jitter is active (zero double-noise)
            cpu_drop = ModalityDropoutConfig(coord_noise_min_angstrom=0.05, coord_noise_max_angstrom=0.20)
            eff_drop = _effective_dropout_cfg_for_model(cfg, cpu_drop)
            assert eff_drop.coord_noise_max_angstrom == 0.0
            assert eff_drop.coord_noise_min_angstrom == 0.0

            # 4. STRUCT_3D smoke-step + 1-epoch train with Muon + WSD + w_aux_phys_ddg + pack_tokens=False
            lw = V2LossWeights.for_tower(IndependentTowerKind.STRUCT_3D)
            lw = V2LossWeights(**{**{k: v for k, v in lw.__dict__.items()}, "w_aux_phys_ddg": 0.25})
            tcfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=1,
                lr=1.0e-3,
                lr_min=2.0e-5,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=42,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=cpu_drop,
                loss_weights=lw,
                optimizer_kind="muon",
                scheduler_kind="wsd",
                pack_tokens=False,
            )
            smoke = run_v2_smoke_step(
                shards_dir=shard_dir,
                model_cfg=cfg,
                train_cfg=tcfg,
                device=torch.device("cpu"),
            )
            assert smoke["smoke_step"] is True
            assert smoke["step_finite"] is True
            assert smoke["model_arch"] == STRUCT3D_V3_MODEL_ARCH
            assert smoke["cpu_coord_noise_max_angstrom"] == 0.0
            assert smoke["gpu_coord_noise_max_angstrom"] == 0.35
            assert smoke["loss_terms"]["aux_phys_ddg"] > 0.0

            out_dir = tmp_path / "run_s3d_v3"
            res = train_v2_model(
                shards_dir=shard_dir,
                out_dir=out_dir,
                model_cfg=cfg,
                train_cfg=tcfg,
                device=torch.device("cpu"),
            )
            assert res["model_arch"] == STRUCT3D_V3_MODEL_ARCH
            assert res["epochs_completed"] == 1
            saved_ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            assert saved_ckpt["model_arch"] == STRUCT3D_V3_MODEL_ARCH
            assert saved_ckpt["model_config"]["use_gnm_dynamics"] is True

    def test_pvvep07_hierarchical_3pillar_fusion_and_gating_edge_cases(self) -> None:
        """INV-V50-FUSION-3: continuity as alpha->0+, packing gate, abstention, MSA IC gate, IDR dual-zero, un-diluted multi-mutants."""
        rng = np.random.Generator(np.random.PCG64(20260505))
        seq_len = 24
        de_3d = rng.normal(0.0, 1.8, size=(seq_len, 20)).astype(np.float32)
        de_evo = rng.normal(0.0, 2.2, size=(seq_len, 20)).astype(np.float32)
        phys_ddg = rng.normal(0.0, 3.0, size=(seq_len, 20)).astype(np.float32)
        prod_gemme = rng.normal(0.0, 2.5, size=(seq_len, 20)).astype(np.float32)
        wt = rng.integers(0, 20, size=seq_len, dtype=np.int64)
        for i in range(seq_len):
            de_3d[i, wt[i]] = 0.0
            de_evo[i, wt[i]] = 0.0
            phys_ddg[i, wt[i]] = 0.0
            prod_gemme[i, wt[i]] = 0.0
        cm = np.ones(seq_len, dtype=np.bool_)
        c_3d = np.full(seq_len, 0.85, dtype=np.float32)
        hmc = np.ones(seq_len, dtype=np.bool_)

        # 1. Exact alpha -> 0+ continuity for BOTH 3D Pillar & MSA Pillar (row-centered RMS!)
        s3d_0, _, _, _ = numpy_pvvep07_fuse_3d_pillar(
            de_3d, c_3d=c_3d, coord_mask=cm, phys_ddg=phys_ddg, fusion_phys_ddg_alpha=0.0
        )
        s3d_eps, _, _, _ = numpy_pvvep07_fuse_3d_pillar(
            de_3d, c_3d=c_3d, coord_mask=cm, phys_ddg=phys_ddg, fusion_phys_ddg_alpha=1.0e-6
        )
        assert float(np.max(np.abs(s3d_0 - s3d_eps))) < 2.0e-5

        smsa_0, _, _, _ = numpy_pvvep07_fuse_msa_pillar(
            de_evo, has_msa_col=hmc, neff=128.0, prod_gemme_delta_e=prod_gemme, fusion_gemme_alpha_max=0.0
        )
        smsa_eps, _, _, _ = numpy_pvvep07_fuse_msa_pillar(
            de_evo, has_msa_col=hmc, neff=128.0, prod_gemme_delta_e=prod_gemme, fusion_gemme_alpha_max=1.0e-6
        )
        assert float(np.max(np.abs(smsa_0 - smsa_eps))) < 2.0e-5

        # 2. Targeted Fix A: AF2 non-local packing gate (k_pack=0 -> no NaN, n_nl=0 isolated helix -> c_3d=0)
        # Straight isolated helix: consecutive Cα separated by 3.8 Å along z -> |i-j|>=6 means dz >= 22.8 Å > 10 Å => n_nl == 0!
        t = np.arange(seq_len, dtype=np.float32)
        ca_helix = np.stack([2.3 * np.cos(t * 1.7), 2.3 * np.sin(t * 1.7), 3.8 * t], axis=-1)
        plddt_hi = np.full(seq_len, 90.0, dtype=np.float32)
        c3d_k0 = compute_pvvep07_afdb_packing_c3d_numpy(
            ca_helix, cm, modality=int(StructureModality.ALPHAFOLD), plddt=plddt_hi, fusion_afdb_pack_k=0.0
        )
        assert np.all(np.isfinite(c3d_k0))
        assert float(np.max(np.abs(c3d_k0 - 0.90))) < 1.0e-6

        c3d_iso = compute_pvvep07_afdb_packing_c3d_numpy(
            ca_helix, cm, modality=int(StructureModality.ALPHAFOLD), plddt=plddt_hi, fusion_afdb_pack_k=4.0
        )
        assert np.all(np.isfinite(c3d_iso))
        assert np.all(c3d_iso == 0.0), "Isolated AF2 helix with n_nl=0 must have c_3d == 0.0"

        # Compact globular fold (radius 4.0 Å): every residue has |i-j|>=6 neighbors within 10 Å => 0 < c_3d < 0.90
        phi = np.linspace(0.0, 4.0 * np.pi, seq_len, dtype=np.float32)
        z_glob = np.linspace(-3.0, 3.0, seq_len, dtype=np.float32)
        ca_glob = np.stack([3.5 * np.cos(phi), 3.5 * np.sin(phi), z_glob], axis=-1)
        c3d_glob = compute_pvvep07_afdb_packing_c3d_numpy(
            ca_glob, cm, modality=int(StructureModality.ALPHAFOLD), plddt=plddt_hi, fusion_afdb_pack_k=4.0
        )
        assert np.all(np.isfinite(c3d_glob))
        assert np.all(c3d_glob > 0.0) and np.all(c3d_glob < 0.90)

        # Experimental structure ignores packing gate -> exact 1.0
        c3d_exp = compute_pvvep07_afdb_packing_c3d_numpy(
            ca_helix, cm, modality=int(StructureModality.EXPERIMENTAL), plddt=plddt_hi, fusion_afdb_pack_k=4.0
        )
        assert np.all(c3d_exp == 1.0)

        # 3. Per-site abstention guards: abstaining phys_ddg / prod_gemme must NOT attenuate neural sites!
        phys_abst = phys_ddg.copy()
        phys_abst[0] = 0.0  # all-zero abstaining site
        phys_abst[1, :] = float("nan")  # all-NaN abstaining site
        s3d_abst, _, _, sig_u3d = numpy_pvvep07_fuse_3d_pillar(
            de_3d, c_3d=c_3d, coord_mask=cm, phys_ddg=phys_abst, fusion_phys_ddg_alpha=0.50
        )
        # On abstaining sites 0 & 1, u_3d == 1.0 * s_3d_nn (NO (1 - 0.5) attenuation!)
        assert np.allclose(s3d_abst[0] * sig_u3d, s3d_0[0], atol=1.0e-5)
        assert np.allclose(s3d_abst[1] * sig_u3d, s3d_0[1], atol=1.0e-5)
        # All-zero phys_ddg globally -> exact fallback to s_3d_nn
        s3d_all0, _, _, _ = numpy_pvvep07_fuse_3d_pillar(
            de_3d, c_3d=c_3d, coord_mask=cm, phys_ddg=np.zeros_like(phys_ddg), fusion_phys_ddg_alpha=0.50
        )
        assert np.allclose(s3d_all0, s3d_0, atol=1.0e-6)

        gemme_abst = prod_gemme.copy()
        gemme_abst[2] = 0.0
        gemme_abst[3, :] = float("nan")
        smsa_abst, _, _, sig_umsa = numpy_pvvep07_fuse_msa_pillar(
            de_evo, has_msa_col=hmc, neff=128.0, prod_gemme_delta_e=gemme_abst, fusion_gemme_alpha_max=0.60
        )
        assert np.allclose(smsa_abst[2] * sig_umsa, smsa_0[2], atol=1.0e-5)
        assert np.allclose(smsa_abst[3] * sig_umsa, smsa_0[3], atol=1.0e-5)

        # 4. Targeted Fix B: MSA IC gate (`mean_shell_cons = 0`, empty `has_msa_col`, `w_eff <= 0`, IDR dual-zero guard!)
        a_empty, b_empty = compute_pvvep07_fusion_weights_numpy(
            c_3d=c_3d,
            shell_cons=np.zeros(seq_len, dtype=np.float32),
            has_msa_col=np.zeros(seq_len, dtype=np.bool_),
            has_msa=True,
            neff=64.0,
            fusion_msa_ic_floor=0.0,
        )
        assert np.all(np.isfinite(a_empty)) and np.all(np.isfinite(b_empty))
        assert np.all(b_empty == 0.0)

        # IDR dual-zero guard: c_3d == 0.0 everywhere, shell_cons == 0.0, lambda == 1.0, has_msa == True -> beta_evo > 0!
        a_idr, b_idr = compute_pvvep07_fusion_weights_numpy(
            c_3d=np.zeros(seq_len, dtype=np.float32),
            shell_cons=np.zeros(seq_len, dtype=np.float32),
            has_msa_col=hmc,
            has_msa=True,
            neff=64.0,
            fusion_cons_lambda=1.0,
            fusion_msa_ic_floor=0.2,
        )
        assert np.all(a_idr == 0.0)
        assert np.all(b_idr > 0.0), "IDR dual-zero guard failed: AF2 IDR with MSA got beta_evo == 0!"

        # 5. Un-diluted multi-mutant cross-terms: changing analytical alphas must NOT dilute Potts J_ij epistasis!
        k = 2
        nbr = np.zeros((seq_len, k), dtype=np.int64)
        em = np.zeros((seq_len, k), dtype=np.bool_)
        j_3d = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        j_ev = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        nbr[2, 0] = 5
        em[2, 0] = True
        nbr[5, 0] = 2
        em[5, 0] = True
        m3 = rng.normal(0.0, 0.4, size=(20, 20)).astype(np.float32)
        me = rng.normal(0.0, 0.4, size=(20, 20)).astype(np.float32)
        j_3d[2, 0] = m3
        j_3d[5, 0] = m3.T
        j_ev[2, 0] = me
        j_ev[5, 0] = me.T

        fus_no_ana = numpy_pvvep07_fuse_towers(
            de_3d=de_3d,
            de_evo=de_evo,
            c_3d=c_3d,
            coord_mask=cm,
            shell_cons=np.full(seq_len, 0.6, dtype=np.float32),
            has_msa_col=hmc,
            neff=128.0,
            fusion_phys_ddg_alpha=0.0,
            fusion_gemme_alpha_max=0.0,
        )
        fus_with_ana = numpy_pvvep07_fuse_towers(
            de_3d=de_3d,
            de_evo=de_evo,
            c_3d=c_3d,
            coord_mask=cm,
            phys_ddg=phys_ddg,
            shell_cons=np.full(seq_len, 0.6, dtype=np.float32),
            has_msa_col=hmc,
            prod_gemme_delta_e=prod_gemme,
            neff=128.0,
            fusion_phys_ddg_alpha=0.40,
            fusion_gemme_alpha_max=0.50,
        )
        muts = [(2, (int(wt[2]) + 1) % 20), (5, (int(wt[5]) + 2) % 20)]
        mm_no_ana = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=fus_no_ana["fused_single_de"],
            wt_aa=wt,
            mutations=muts,
            alpha_3d=fus_no_ana["alpha_3d"],
            beta_evo=fus_no_ana["beta_evo"],
            s3d_potts=(j_3d, nbr, em, fus_no_ana["sigma_3d"]),
            evo_potts=(j_ev, nbr, em, fus_no_ana["sigma_evo"], None, None),
        )
        mm_with_ana = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=fus_with_ana["fused_single_de"],
            wt_aa=wt,
            mutations=muts,
            alpha_3d=fus_with_ana["alpha_3d"],
            beta_evo=fus_with_ana["beta_evo"],
            s3d_potts=(j_3d, nbr, em, fus_with_ana["sigma_3d"]),
            evo_potts=(j_ev, nbr, em, fus_with_ana["sigma_evo"], None, None),
        )
        epi_no_ana = mm_no_ana - sum(float(fus_no_ana["fused_single_de"][p, a]) for p, a in muts)
        epi_with_ana = mm_with_ana - sum(float(fus_with_ana["fused_single_de"][p, a]) for p, a in muts)
        assert abs(epi_no_ana) > 1.0e-5
        self.assertAlmostEqual(epi_no_ana, epi_with_ana, delta=1.0e-6)

    def test_hopfield_multi_mutant_and_s2_indel_thermodynamics(self) -> None:
        rng = np.random.Generator(np.random.PCG64(777))
        seq_len, k, r_phy = 16, 4, 8
        h_i = rng.normal(0.0, 0.5, size=(seq_len, 20)).astype(np.float32)
        h_i -= h_i.mean(axis=-1, keepdims=True)
        nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
        edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
        j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        for i in range(seq_len):
            s = 0
            for d_off in (-2, -1, 1, 2):
                j = i + d_off
                if 0 <= j < seq_len:
                    nbr_idx[i, s] = j
                    edge_mask[i, s] = True
                    s += 1
        for i in range(seq_len):
            for ks in range(k):
                if edge_mask[i, ks]:
                    j = int(nbr_idx[i, ks])
                    if i < j:
                        mat = rng.normal(0.0, 0.2, size=(20, 20)).astype(np.float32)
                        mat -= mat.mean(axis=-1, keepdims=True)
                        mat -= mat.mean(axis=-2, keepdims=True)
                        j_ij[i, ks] = mat
                        rev = int(np.where(edge_mask[j] & (nbr_idx[j] == i))[0][0])
                        j_ij[j, rev] = mat.T

        hop_w = rng.normal(0.0, 0.3, size=(seq_len, 20, r_phy)).astype(np.float32)
        hop_w -= hop_w.mean(axis=-2, keepdims=True)
        hop_g = np.linspace(0.05, 0.25, r_phy, dtype=np.float32)
        wt = rng.integers(0, 20, size=seq_len, dtype=np.int64)

        def _brute_energy(seq: np.ndarray) -> float:
            e = float(sum(h_i[i, seq[i]] for i in range(seq_len)))
            for i in range(seq_len):
                for ks in range(k):
                    if edge_mask[i, ks] and i < int(nbr_idx[i, ks]):
                        j = int(nbr_idx[i, ks])
                        e += float(j_ij[i, ks, seq[i], seq[j]])
            for i in range(seq_len):
                for j in range(i + 1, seq_len):
                    e += float(np.sum(hop_g * hop_w[i, seq[i]] * hop_w[j, seq[j]]))
            return e

        muts = [(2, (int(wt[2]) + 3) % 20), (3, (int(wt[3]) + 5) % 20), (11, (int(wt[11]) + 1) % 20)]
        mut_seq = wt.copy()
        for p, a in muts:
            mut_seq[p] = a
        de_fast = numpy_pvvep07_multi_mutant_delta_e(
            h_i, j_ij, nbr_idx, edge_mask, wt, muts, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
        )
        de_brute = _brute_energy(mut_seq) - _brute_energy(wt)
        assert abs(de_fast - de_brute) < 1.0e-5

        hmm_logits = rng.normal(-2.0, 0.5, size=(seq_len, 4)).astype(np.float32)
        ins_logits = rng.normal(0.0, 0.5, size=(seq_len, 20)).astype(np.float32)
        cond, _ = numpy_pvvep07_single_mutant_delta_e(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
        )
        sigma = numpy_pvvep07_tower_rms_scale(cond)

        assert (
            score_pvvep07_indel_edit_numpy(
                wt_aa=wt,
                del_start=4,
                del_end=7,
                ins_aa=wt[4:7],
                h_i=h_i,
                j_ij=j_ij,
                nbr_idx=nbr_idx,
                edge_mask=edge_mask,
                indel_hmm_logits=hmm_logits,
                ins_aa_logits=ins_logits,
                sigma=sigma,
                hopfield_w=hop_w,
                hopfield_gamma_eff=hop_g,
            )
            == 0.0
        )

        sub_ins = np.array([(int(wt[5]) + 1) % 20, (int(wt[6]) + 2) % 20], dtype=np.int64)
        sc_eq = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=5,
            del_end=7,
            ins_aa=sub_ins,
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=hmm_logits,
            ins_aa_logits=ins_logits,
            sigma=sigma,
            hopfield_w=hop_w,
            hopfield_gamma_eff=hop_g,
        )
        expected_eq = (
            numpy_pvvep07_multi_mutant_delta_e(
                h_i,
                j_ij,
                nbr_idx,
                edge_mask,
                wt,
                [(5, int(sub_ins[0])), (6, int(sub_ins[1]))],
                hopfield_w=hop_w,
                hopfield_gamma_eff=hop_g,
            )
            / sigma
        )
        assert abs(sc_eq - expected_eq) < 1.0e-5

        zero_hmm = np.zeros_like(hmm_logits)
        sc_del_with_hop = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=5,
            del_end=8,
            ins_aa=np.array([], dtype=np.int64),
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=zero_hmm,
            ins_aa_logits=ins_logits,
            sigma=1.0,
            hopfield_w=hop_w,
            hopfield_gamma_eff=hop_g,
            indel_reg_half_win=0,
        )
        sc_del_no_hop = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=5,
            del_end=8,
            ins_aa=np.array([], dtype=np.int64),
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=zero_hmm,
            ins_aa_logits=ins_logits,
            sigma=1.0,
            hopfield_w=None,
            hopfield_gamma_eff=None,
            indel_reg_half_win=0,
        )
        brute_hop_rem = 0.0
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                if (5 <= i < 8) or (5 <= j < 8):
                    brute_hop_rem += float(np.sum(hop_g * hop_w[i, wt[i]] * hop_w[j, wt[j]]))
        assert abs((sc_del_no_hop - sc_del_with_hop) - brute_hop_rem) < 1.0e-5

        s_reg = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=6,
            del_end=8,
            ins_aa=np.array([], dtype=np.int64),
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=hmm_logits,
            ins_aa_logits=ins_logits,
            sigma=sigma,
            hopfield_w=hop_w,
            hopfield_gamma_eff=hop_g,
            indel_reg_beta=0.5,
            indel_reg_half_win=3,
        )
        s_ins = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=7,
            del_end=7,
            ins_aa=np.array([0, 4], dtype=np.int64),
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=hmm_logits,
            ins_aa_logits=ins_logits,
            sigma=sigma,
            hopfield_w=hop_w,
            hopfield_gamma_eff=hop_g,
            indel_reg_beta=0.5,
            indel_reg_half_win=3,
        )
        assert math.isfinite(s_reg) and math.isfinite(s_ins)

    def test_muon_wsd_progressive_crop_train_and_resume(self) -> None:
        from vep_train.train_v2 import scan_v2_corpus_metadata

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shard_dir = _write_synthetic_pvvshd04_corpus(
                tmp_path / "pvvshd04",
                specs=[
                    ("P00001", 40, 0, 256.0),
                    ("P00002", 36, 0, 128.0),
                    ("P00003", 28, 1, 512.0),
                    ("P00004", 34, 2, 16.0),
                ],
            )
            cfg = EvoTowerV4Config.for_hidden_dim(32, num_layers=2, dropout=0.0, use_priv3d_aux=True)

            m = EvoTowerV4(cfg)
            muon_p, ad_dec, ad_nodec = partition_params_for_muon(m)
            assert len(muon_p) > 0 and len(ad_dec) > 0 and len(ad_nodec) > 0
            assert all(p.ndim == 2 for p in muon_p)
            opt = MuonWithAdamW(m, muon_lr=0.02, adamw_lr=1.0e-3)
            sched = build_wsd_scheduler(
                opt, total_steps=100, warmup_frac=0.02, decay_frac=0.20, lr_min_ratio=0.02, decay_type="cosine"
            )
            lrs = []
            for _ in range(100):
                lrs.append(opt.param_groups[0]["lr"])
                opt.step()
                sched.step()
            assert lrs[0] < lrs[1]
            assert abs(lrs[10] - 0.02) < 1.0e-7
            assert abs(lrs[70] - 0.02) < 1.0e-7
            assert lrs[-1] < 0.002

            _, metas = scan_v2_corpus_metadata(shard_dir, tower_kind=IndependentTowerKind.EVO_V4, folds={0, 2})
            sampler = V2TokenBudgetBatchSampler(
                metas,
                tower_kind=IndependentTowerKind.EVO_V4,
                max_tokens=1000,
                max_batch_size=1,
                shuffle=False,
                pack_mode=True,
            )
            batches = sampler.build_batches()
            assert len(batches) == 1 and len(batches[0]) == 3

            lw = V2LossWeights(
                w_potts_wt=0.0,
                wt_label_smoothing=0.0,
                w_homolog_nll=1.0,
                w_deep_msa_kl=0.5,
                w_indel_hmm=0.25,
                w_ins_aa=0.15,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.1,
                w_aux_phylo_rate=0.05,
                w_aux_burial_hse=0.1,
                w_aux_dssp_ss=0.1,
                w_aux_gnm_dynamics=0.1,
                w_aux_phys_ddg=0.1,
                msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
            )
            tcfg_1 = V2TrainConfig(
                tower_kind=IndependentTowerKind.EVO_V4,
                val_fold=1,
                epochs=1,
                lr=1.0e-3,
                lr_min=2.0e-5,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=42,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=ModalityDropoutConfig(max_train_crop_len=48, msa_col_mask_prob=0.15),
                loss_weights=lw,
                optimizer_kind="muon",
                scheduler_kind="wsd",
                pack_tokens=True,
                pack_pad_multiple=64,
                decoupled_masking=True,
                homolog_k_sub=4,
                progressive_crop_len=32,
                progressive_crop_until_epoch=1,
            )
            out_dir = tmp_path / "run_muon"
            res1 = train_v2_model(
                shards_dir=shard_dir,
                out_dir=out_dir,
                model_cfg=cfg,
                train_cfg=tcfg_1,
                device=torch.device("cpu"),
            )
            assert res1["epochs_completed"] == 1
            assert (out_dir / "last.pt").is_file()

            tcfg_2 = V2TrainConfig(
                tower_kind=IndependentTowerKind.EVO_V4,
                val_fold=1,
                epochs=2,
                lr=1.0e-3,
                lr_min=2.0e-5,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=42,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=ModalityDropoutConfig(max_train_crop_len=48, msa_col_mask_prob=0.15),
                loss_weights=lw,
                optimizer_kind="muon",
                scheduler_kind="wsd",
                pack_tokens=True,
                pack_pad_multiple=64,
                decoupled_masking=True,
                homolog_k_sub=4,
                progressive_crop_len=32,
                progressive_crop_until_epoch=1,
            )
            res2 = train_v2_model(
                shards_dir=shard_dir,
                out_dir=out_dir,
                model_cfg=cfg,
                train_cfg=tcfg_2,
                device=torch.device("cpu"),
                resume_path=out_dir / "last.pt",
            )
            assert res2["epochs_completed"] == 2
            assert res2["global_step"] > res1["global_step"]

    def test_boltz_wt_gamma0_and_eval_disjoint_dev_pvvshd04_pvvep07(self) -> None:
        phi0 = np.array([[-2.0, -1.0, 0.5] + [-0.5] * 17], dtype=np.float32)
        wt = np.array([0], dtype=np.uint8)
        t_jet = np.array([0.8], dtype=np.float32)
        p0 = apply_boltz_wt_gamma0_numpy(phi0, wt, t_jet, beta=4.0, gamma0=0.0)
        assert np.array_equal(p0, phi0)
        p1 = apply_boltz_wt_gamma0_numpy(phi0, wt, t_jet, beta=4.0, gamma0=0.5)
        p2 = apply_boltz_wt_gamma0_numpy(phi0, wt, t_jet, beta=4.0, gamma0=2.0)
        assert p2[0, 0] > p1[0, 0] > p0[0, 0]
        assert np.array_equal(p1[0, 1:], phi0[0, 1:])

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            dev_dir = tmp_path / "dev_v5"
            _write_synthetic_pvvshd04_corpus(
                dev_dir / "pvvshd04",
                specs=[("DEV_S1", 20, 1, 256.0), ("DEV_C1", 22, 1, 300.0)],
                seed=555,
            )
            with PvvshdCorpus(dev_dir / "pvvshd04") as corpus:
                from vep_train.constants import AA_ALPHABET

                seq_s1 = "".join(AA_ALPHABET[int(a)] for a in corpus[0].aa_u8)
                seq_c1 = "".join(AA_ALPHABET[int(a)] for a in corpus[1].aa_u8)

            (dev_dir / "manifest.json").write_text(
                json.dumps({"pvvshd01_shards_dir": "pvvshd04", "max_id_to_proteingym_overall": 0.1}),
                encoding="utf-8",
            )
            with (dev_dir / "dev_proteins.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "axis", "gene_or_protein", "uniprot_ac", "seq_len", "has_3d", "has_msa", "pvvshd01_fold", "is_fold_held_out", "max_id_to_train_folds", "is_unseen_strict", "max_id_to_proteingym"])
                w.writerow(["DEV_S1", "s669", "S1", "P1", 20, 1, 1, "fold_1_val", 1, 0.1, 1, 0.1])
                w.writerow(["DEV_C1", "clinvar", "C1", "P2", 22, 1, 1, "fold_1_val", 1, 0.1, 1, 0.1])
            with (dev_dir / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
                for pos in (2, 5, 9):
                    wt_c = seq_s1[pos - 1]
                    mut_c = "A" if wt_c != "A" else "G"
                    w.writerow(["DEV_S1", wt_c, pos, mut_c, -1.0 * pos])
            with (dev_dir / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
                for pos, lbl in [(3, 1), (6, 0), (10, 1), (14, 0)]:
                    wt_c = seq_c1[pos - 1]
                    mut_c = "A" if wt_c != "A" else "G"
                    w.writerow(["DEV_C1", "C1", wt_c, pos, mut_c, lbl, 2])

            from vep_train.evo_v5 import EVO_V5_MODEL_ARCH, EvoTowerV5, EvoTowerV5Config

            torch.manual_seed(99)
            s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(32, num_layers=1, dropout=0.0)
            evo_cfg = EvoTowerV5Config.for_hidden_dim(32, num_layers=1, k_neighbors=24, j_low_rank=8, dropout=0.0, use_priv3d_aux=False)
            s3d_ckpt = tmp_path / "s3d_v3_dev.pt"
            evo_ckpt = tmp_path / "evo_v5_dev.pt"
            torch.save(
                {"model_arch": STRUCT3D_V3_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": Struct3dTowerV3(s3d_cfg).state_dict()},
                s3d_ckpt,
            )
            torch.save(
                {"model_arch": EVO_V5_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": EvoTowerV5(evo_cfg).state_dict()},
                evo_ckpt,
            )

            rep_pt = evaluate_disjoint_dev(
                dev_dir=dev_dir,
                checkpoint_path=s3d_ckpt,
                evo_checkpoint_path=evo_ckpt,
                pvvshd_subdir="auto",
                fusion_weight=2.0,
                fusion_mode="c3d_gated_additive_cons",
                boltz_wt_gamma0=0.5,
                device="cpu",
            )
            assert rep_pt["pvvshd_subdir"] == "pvvshd04"
            assert rep_pt["model"]["boltz_wt_gamma0"] == 0.5
            assert "3d_plus_msa" in rep_pt["regimes"]

            out_bin = tmp_path / "dev_model_v5.pvvep"
            export_pvvep07_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_bin,
                boltz_wt_gamma0=0.5,
                parity_tol=5.0e-5,
            )
            rep_bin = evaluate_disjoint_dev(
                dev_dir=dev_dir,
                pvvep_path=out_bin,
                pvvshd_subdir="auto",
            )
            assert rep_bin["model"]["backend"] == "pvvep07_numpy_mmap"
            assert rep_bin["model"]["fusion_weight"] == 2.0
            assert rep_bin["model"]["fusion_mode"] == "c3d_gated_additive_cons"
            assert abs(
                rep_bin["regimes"]["3d_plus_msa"]["s669"]["all"]["spearman_pooled"]
                - rep_pt["regimes"]["3d_plus_msa"]["s669"]["all"]["spearman_pooled"]
            ) < 1.0e-5

            # Verify drop_hopfield=True matches PyTorch <-> PVVEP07 binary
            rep_pt_dh0 = evaluate_disjoint_dev(
                dev_dir=dev_dir,
                checkpoint_path=s3d_ckpt,
                evo_checkpoint_path=evo_ckpt,
                pvvshd_subdir="auto",
                fusion_weight=2.0,
                fusion_mode="c3d_gated_additive_cons",
                boltz_wt_gamma0=0.5,
                drop_hopfield=True,
                device="cpu",
            )
            out_bin_dh0 = tmp_path / "dev_model_v5_dh0.pvvep"
            meta_dh0 = export_pvvep07_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_bin_dh0,
                boltz_wt_gamma0=0.5,
                drop_hopfield=True,
                parity_tol=5.0e-5,
            )
            assert meta_dh0["evo_drop_hopfield"] is True
            with MmapPvvep07Model(out_bin_dh0, verify_checksums=True) as m_dh0:
                assert np.all(m_dh0.evo_members[0].tensors["hopfield_gamma"] == 0.0)
            rep_bin_dh0 = evaluate_disjoint_dev(
                dev_dir=dev_dir,
                pvvep_path=out_bin_dh0,
                pvvshd_subdir="auto",
                fusion_mode="c3d_gated_additive_cons",
            )
            assert abs(
                rep_bin_dh0["regimes"]["3d_plus_msa"]["s669"]["all"]["spearman_pooled"]
                - rep_pt_dh0["regimes"]["3d_plus_msa"]["s669"]["all"]["spearman_pooled"]
            ) < 1.0e-5
            assert abs(
                rep_bin_dh0["regimes"]["msa_only"]["s669"]["all"]["spearman_pooled"]
                - rep_pt_dh0["regimes"]["msa_only"]["s669"]["all"]["spearman_pooled"]
            ) < 1.0e-5

    def test_eval_disjoint_dev_pvvep07_3pillar_header_fusion_parity(self) -> None:
        """eval_disjoint_dev on PVVEP07 binary honors all header 3-pillar & gating knobs to < 1e-5."""
        import csv

        from vep_train.constants import (
            AA_ALPHABET,
            AuxPresenceFlags,
            MsaDepthTier,
            compute_evo_v4_shell_conservation_from_node_feat_numpy,
        )
        from vep_train.dataset import PvvshdCorpus
        from vep_train.eval_disjoint_dev import AA_TO_IDX, evaluate_disjoint_dev
        from vep_train.export_pvvep import (
            MmapPvvep07Model,
            compute_pvvep07_afdb_packing_c3d_numpy,
            export_pvvep07_binary,
            numpy_infer_pvvep07_evo,
            numpy_infer_pvvep07_struct3d,
            numpy_pvvep07_fuse_3d_pillar,
            numpy_pvvep07_fuse_msa_pillar,
            numpy_pvvep07_fuse_towers,
            numpy_pvvep07_single_mutant_delta_e,
            numpy_pvvep07_tower_rms_scale,
            quarantine_struct3d_query_edges_numpy,
        )
        from vep_train.evo_v5 import (
            EVO_V5_MODEL_ARCH,
            EvoTowerV5,
            EvoTowerV5Config,
            build_evo_v5_sample_numpy,
        )
        from vep_train.features import ModalityDropoutConfig
        from vep_train.model_v2 import (
            STRUCT3D_V3_MODEL_ARCH,
            Struct3dTowerV3,
            Struct3dTowerV3Config,
            build_struct3d_v2_sample_numpy,
        )

        torch.manual_seed(5511)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dev_dir = tmp_path / "dev_v3_synth"
            shd_dir = dev_dir / "pvvshd04"
            _write_synthetic_pvvshd04_corpus(
                shd_dir,
                specs=[
                    ("V5DEV0", 28, 1, 128.0),
                    ("V5DEV1", 28, 1, 64.0),
                    ("V5DEV2", 28, 1, 96.0),
                    ("V5DEV3", 28, 1, 48.0),
                ],
                seed=119,
            )
            (dev_dir / "manifest.json").write_text(
                json.dumps({"pvvshd01_shards_dir": "pvvshd04", "max_id_to_proteingym_overall": 0.1}),
                encoding="utf-8",
            )

            rng = np.random.Generator(np.random.PCG64(7711))
            prod_gemme_map: dict[str, np.ndarray] = {}
            with PvvshdCorpus(shd_dir) as corpus:
                prots: list[list[Any]] = []
                s669_rows: list[list[Any]] = []
                clin_rows: list[list[Any]] = []
                for idx in range(len(corpus)):
                    v = corpus[idx]
                    acc = v.accession
                    seq = "".join(AA_ALPHABET[int(a)] for a in v.aa_u8)
                    axis = "s669" if idx < 2 else "clinvar"
                    prots.append([acc, axis, f"G{idx}", f"U{idx}", len(seq), 1, 1, "fold_1_val", 1, 0.1, 1, 0.1])
                    g_mat = rng.normal(0.0, 1.5, size=(len(seq), 20)).astype(np.float32)
                    g_mat[np.arange(len(seq)), v.aa_u8] = 0.0
                    prod_gemme_map[acc] = g_mat
                    for pos in (2, 8, 15, 22):
                        wt_c = seq[pos]
                        mut_c = AA_ALPHABET[(int(v.aa_u8[pos]) + 3) % 20]
                        if axis == "s669":
                            s669_rows.append([acc, wt_c, pos + 1, mut_c, round(-1.2 + 0.4 * pos, 2)])
                        else:
                            lbl = 1 if (pos % 2 == 0) else 0
                            clin_rows.append([acc, f"GENE{idx}", wt_c, pos + 1, mut_c, lbl, 2])
            with (dev_dir / "dev_proteins.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "axis", "gene_or_protein", "uniprot_ac", "seq_len", "has_3d", "has_msa", "pvvshd01_fold", "is_fold_held_out", "max_id_to_train_folds", "is_unseen_strict", "max_id_to_proteingym"])
                w.writerows(prots)
            with (dev_dir / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
                w.writerows(s669_rows)
            with (dev_dir / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
                w.writerows(clin_rows)
            gemme_npz = tmp_path / "prod_gemme.npz"
            np.savez(gemme_npz, **prod_gemme_map)

            s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(32, num_layers=1, dropout=0.0)
            evo_cfg = EvoTowerV5Config.for_hidden_dim(32, num_layers=1, k_neighbors=24, j_low_rank=8, dropout=0.0, use_priv3d_aux=False)
            s3d_ckpt = tmp_path / "s3d_v3.pt"
            evo_ckpt = tmp_path / "evo_v5.pt"
            torch.save(
                {"model_arch": STRUCT3D_V3_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": Struct3dTowerV3(s3d_cfg).state_dict()},
                s3d_ckpt,
            )
            torch.save(
                {"model_arch": EVO_V5_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": EvoTowerV5(evo_cfg).state_dict()},
                evo_ckpt,
            )

            out_bin = tmp_path / "v5_3pillar.pvvep"
            export_pvvep07_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_bin,
                fusion_weight=1.75,
                fusion_cons_lambda=0.40,
                fusion_phys_ddg_alpha=0.25,
                fusion_gemme_alpha_max=0.35,
                fusion_gemme_neff_mid=12.0,
                fusion_gemme_gap_power=0.5,
                fusion_msa_ic_floor=0.20,
                fusion_afdb_pack_k=4.0,
                parity_tol=5.0e-5,
            )

            preds_csv = tmp_path / "preds.csv"
            rep = evaluate_disjoint_dev(
                dev_dir=dev_dir,
                pvvep_path=out_bin,
                prod_gemme_npz=gemme_npz,
                out_preds_csv=preds_csv,
            )
            m_meta = rep["model"]
            assert abs(m_meta["fusion_weight"] - 1.75) < 1e-6
            assert abs(m_meta["fusion_cons_lambda"] - 0.40) < 1e-6
            assert abs(m_meta["fusion_phys_ddg_alpha"] - 0.25) < 1e-6
            assert abs(m_meta["fusion_gemme_alpha_max"] - 0.35) < 1e-6
            assert abs(m_meta["fusion_gemme_neff_mid"] - 12.0) < 1e-6
            assert abs(m_meta["fusion_gemme_gap_power"] - 0.5) < 1e-6
            assert abs(m_meta["fusion_msa_ic_floor"] - 0.20) < 1e-6
            assert abs(m_meta["fusion_afdb_pack_k"] - 4.0) < 1e-6

            # Compute independent direct reference predictions via numpy_pvvep07_fuse_towers
            ref_by_regime: dict[str, dict[str, np.ndarray]] = {"3d_only": {}, "msa_only": {}, "3d_plus_msa": {}}
            with MmapPvvep07Model(out_bin, verify_checksums=True) as mm, PvvshdCorpus(shd_dir) as corpus:
                h5 = mm.header
                drop = ModalityDropoutConfig()
                for idx in range(len(corpus)):
                    v = corpus[idx]
                    acc = v.accession
                    cm_bool = np.asarray(v.coord_mask_u8, dtype=np.uint8) > 0
                    coords = np.asarray(v.coord_n_ca_c_o_f32, dtype=np.float32).reshape(len(cm_bool), 4, 3)
                    valid_12 = cm_bool & np.all(np.isfinite(coords.reshape(len(cm_bool), 12)), axis=-1)
                    q_arr = (
                        np.nan_to_num(np.asarray(v.coord_qual_f16, dtype=np.float32), nan=0.0, posinf=100.0, neginf=0.0)
                        if v.coord_qual_f16 is not None
                        else None
                    )
                    c3d = compute_pvvep07_afdb_packing_c3d_numpy(
                        coords[:, 1, :],
                        valid_12,
                        modality=int(v.record["modality"]),
                        plddt=q_arr,
                        fusion_afdb_pack_k=h5.fusion_afdb_pack_k,
                    )
                    s3d = build_struct3d_v2_sample_numpy(
                        v, is_training=False, model_cfg=s3d_cfg, dropout_cfg=drop, partner_dropout_prob=0.0, pocket_dropout_prob=0.0
                    )
                    sevo = build_evo_v5_sample_numpy(v, is_training=False, model_cfg=evo_cfg, dropout_cfg=drop)
                    h3, j3, _, _ = numpy_infer_pvvep07_struct3d(
                        mm,
                        base_node_feat=s3d.base_node_feat,
                        coord_n_ca_c_o=s3d.coord_n_ca_c_o,
                        coord_mask=s3d.coord_mask,
                        torsion_pair_contig=s3d.torsion_pair_contig,
                        query_len=s3d.query_len,
                        nbr_idx=s3d.nbr_idx,
                        edge_mask=s3d.edge_mask,
                        has_3d_edge=s3d.has_3d_edge,
                        rev_edge_slot=s3d.rev_edge_slot,
                        same_chain=s3d.same_chain,
                    )
                    nq, eq, _ = quarantine_struct3d_query_edges_numpy(
                        s3d.nbr_idx, s3d.edge_mask, s3d.rev_edge_slot, s3d.same_chain, s3d.query_len, h5.s3d_k_neighbors
                    )
                    c3, de3 = numpy_pvvep07_single_mutant_delta_e(h3, j3, nq, eq, s3d.aa_u8)
                    sig3 = numpy_pvvep07_tower_rms_scale(c3, site_weights=c3d, eps=h5.rms_eps, min_scale=h5.rms_min_scale)

                    he, je, hw, hg, _, _ = numpy_infer_pvvep07_evo(
                        mm,
                        node_feat=sevo.node_feat,
                        nbr_idx=sevo.nbr_idx,
                        edge_mask=sevo.edge_mask,
                        rev_edge_slot=sevo.rev_edge_slot,
                        apc_mi_val=sevo.apc_mi_val,
                        gauss_dca_frob=sevo.gauss_dca_frob,
                        is_local_seq=sevo.is_local_seq,
                        gauss_dca_edge_stats=sevo.gauss_dca_edge_stats,
                        gdca_u=sevo.gdca_u,
                        gdca_v=sevo.gdca_v,
                        gdca_k_fwd=sevo.gdca_k_fwd,
                        gdca_k_rev=sevo.gdca_k_rev,
                        gdca_j=sevo.gdca_j,
                    )
                    ce, dee = numpy_pvvep07_single_mutant_delta_e(
                        he, je, sevo.nbr_idx, sevo.edge_mask, sevo.aa_u8, hopfield_w=hw, hopfield_gamma_eff=hg
                    )
                    hmc = sevo.node_feat[:, 115] > 0.5
                    sige = numpy_pvvep07_tower_rms_scale(ce, site_weights=hmc.astype(np.float32), eps=h5.rms_eps, min_scale=h5.rms_min_scale)
                    phys = (
                        np.asarray(v.phys_ddg_f16, dtype=np.float32)
                        if ((int(v.record["aux_flags"]) & int(AuxPresenceFlags.HAS_PHYS_DDG)) != 0 and v.phys_ddg_f16 is not None)
                        else None
                    )
                    sc_full = v.tier_scalars_f16(MsaDepthTier.FULL)
                    gf = np.asarray(sc_full[:, 2], dtype=np.float32) if sc_full is not None else None
                    sh_cons = compute_evo_v4_shell_conservation_from_node_feat_numpy(sevo.node_feat)
                    neff = float(v.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])

                    s3_ref, _, _, _ = numpy_pvvep07_fuse_3d_pillar(
                        de3, c_3d=c3d, coord_mask=valid_12, phys_ddg=phys, fusion_phys_ddg_alpha=h5.fusion_phys_ddg_alpha,
                        rms_eps=h5.rms_eps, rms_min_scale=h5.rms_min_scale, sigma_3d=sig3,
                    )
                    sm_ref, _, _, _ = numpy_pvvep07_fuse_msa_pillar(
                        dee, has_msa_col=hmc, neff=neff, gap_frac=gf, prod_gemme_delta_e=prod_gemme_map[acc],
                        fusion_gemme_alpha_max=h5.fusion_gemme_alpha_max, fusion_gemme_neff_mid=h5.fusion_gemme_neff_mid,
                        fusion_gemme_gap_power=h5.fusion_gemme_gap_power, rms_eps=h5.rms_eps, rms_min_scale=h5.rms_min_scale,
                        sigma_evo=sige,
                    )
                    fus_ref = numpy_pvvep07_fuse_towers(
                        de_3d=de3, de_evo=dee, c_3d=c3d, coord_mask=valid_12, phys_ddg=phys, shell_cons=sh_cons,
                        has_msa_col=hmc, gap_frac=gf, prod_gemme_delta_e=prod_gemme_map[acc], neff=neff,
                        fusion_weight=h5.fusion_weight, neff_ramp_k=h5.neff_ramp_k, rms_eps=h5.rms_eps,
                        rms_min_scale=h5.rms_min_scale, fusion_cons_lambda=h5.fusion_cons_lambda,
                        fusion_gemme_alpha_max=h5.fusion_gemme_alpha_max, fusion_gemme_neff_mid=h5.fusion_gemme_neff_mid,
                        fusion_gemme_gap_power=h5.fusion_gemme_gap_power, fusion_phys_ddg_alpha=h5.fusion_phys_ddg_alpha,
                        fusion_msa_ic_floor=h5.fusion_msa_ic_floor, sigma_3d=sig3, sigma_evo=sige,
                    )
                    ref_by_regime["3d_only"][acc] = s3_ref
                    ref_by_regime["msa_only"][acc] = sm_ref
                    ref_by_regime["3d_plus_msa"][acc] = fus_ref["fused_single_de"]

            checked = 0
            with preds_csv.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    acc = row["accession"]
                    mut_str = row["mutation"]
                    pos0 = int(mut_str[1:-1]) - 1
                    mut_idx = AA_TO_IDX[mut_str[-1]]
                    for reg in ("3d_only", "msa_only", "3d_plus_msa"):
                        pred_v = float(row[f"delta_e_{reg}"])
                        ref_v = float(ref_by_regime[reg][acc][pos0, mut_idx])
                        assert abs(pred_v - ref_v) < 1.0e-5, f"{reg} {acc} pos={pos0}: {pred_v} vs {ref_v}"
                        checked += 1
            assert checked == 48

    def test_s2_equal_length_indel_nonuniform_weights_and_rms_min_scale_parity(self) -> None:
        """Equal-length S2 indels with non-uniform site_weights & rms_min_scale match Rust multi-mutant bit-for-bit."""
        from vep_train.export_pvvep import (
            numpy_fuse_pvvep07_multi_mutant,
            numpy_pvvep07_single_mutant_delta_e,
            score_pvvep07_indel_edit_numpy,
        )

        rng = np.random.Generator(np.random.PCG64(9091))
        seq_len, k, rank = 10, 4, 4
        h_i = rng.normal(0.0, 0.8, size=(seq_len, 20)).astype(np.float32)
        h_i -= h_i.mean(axis=-1, keepdims=True)
        j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        nbr_idx = np.zeros((seq_len, k), dtype=np.int32)
        edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
        for i in range(seq_len):
            nbrs = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < seq_len]
            for s_idx, j in enumerate(nbrs):
                nbr_idx[i, s_idx] = j
                edge_mask[i, s_idx] = True
                if i < j:
                    blk = rng.normal(0.0, 0.25, size=(20, 20)).astype(np.float32)
                    blk -= blk.mean(axis=-1, keepdims=True)
                    blk -= blk.mean(axis=-2, keepdims=True)
                    j_ij[i, s_idx] = blk
        for i in range(seq_len):
            for s_idx in range(k):
                if edge_mask[i, s_idx]:
                    j = int(nbr_idx[i, s_idx])
                    if j < i:
                        rev = int(np.where(edge_mask[j] & (nbr_idx[j] == i))[0][0])
                        j_ij[i, s_idx] = j_ij[j, rev].T

        hop_w = rng.normal(0.0, 0.3, size=(seq_len, 20, rank)).astype(np.float32)
        hop_w -= hop_w.mean(axis=1, keepdims=True)
        hop_g = np.array([0.2, 0.35, 0.15, 0.25], dtype=np.float32)
        hmm_l = rng.normal(-2.0, 0.5, size=(seq_len, 4)).astype(np.float32)
        ins_l = rng.normal(0.0, 0.5, size=(seq_len, 20)).astype(np.float32)
        wt = np.arange(seq_len, dtype=np.int64) % 20
        sw = np.linspace(0.15, 0.95, seq_len, dtype=np.float32)

        # Sigma intentionally smaller than non-default rms_min_scale=0.5 to prove rms_min_scale is honored!
        sigma_small = 0.10
        rms_floor = 0.50
        p0, p1 = 3, 4
        a0, a1 = (int(wt[p0]) + 5) % 20, (int(wt[p1]) + 7) % 20
        ins_eq = np.array([a0, a1], dtype=np.int64)

        # (a) Default register_sub_de=None: must match per-site weighted single ΔE / rms_floor + midpoint Potts/Hopfield
        _, de_mat = numpy_pvvep07_single_mutant_delta_e(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
        )
        single_weighted = sw.astype(np.float64)[:, None] * de_mat.astype(np.float64) / rms_floor
        ref_eq = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=single_weighted,
            wt_aa=wt,
            mutations=[(p0, a0), (p1, a1)],
            alpha_3d=np.zeros(seq_len, dtype=np.float32),
            beta_evo=sw,
            evo_potts=(j_ij, nbr_idx, edge_mask, sigma_small, hop_w, hop_g),
            rms_min_scale=rms_floor,
        )
        got_eq = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=p0,
            del_end=p1 + 1,
            ins_aa=ins_eq,
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=hmm_l,
            ins_aa_logits=ins_l,
            sigma=sigma_small,
            site_weights=sw,
            hopfield_w=hop_w,
            hopfield_gamma_eff=hop_g,
            rms_min_scale=rms_floor,
        )
        assert abs(got_eq - ref_eq) < 1.0e-12, f"Equal-length S2 mismatch: {got_eq} vs {ref_eq}"

        # (b) Custom 3-pillar register_sub_de: must use per-site register_sub_de + exact midpoint Potts/Hopfield cross-terms
        custom_fused = rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
        custom_fused[np.arange(seq_len), wt] = 0.0
        ref_custom = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=custom_fused,
            wt_aa=wt,
            mutations=[(p0, a0), (p1, a1)],
            alpha_3d=np.zeros(seq_len, dtype=np.float32),
            beta_evo=sw,
            evo_potts=(j_ij, nbr_idx, edge_mask, sigma_small, hop_w, hop_g),
            rms_min_scale=rms_floor,
        )
        got_custom = score_pvvep07_indel_edit_numpy(
            wt_aa=wt,
            del_start=p0,
            del_end=p1 + 1,
            ins_aa=ins_eq,
            h_i=h_i,
            j_ij=j_ij,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            indel_hmm_logits=hmm_l,
            ins_aa_logits=ins_l,
            sigma=sigma_small,
            site_weights=sw,
            hopfield_w=hop_w,
            hopfield_gamma_eff=hop_g,
            register_sub_de=custom_fused,
            rms_min_scale=rms_floor,
        )
        assert abs(got_custom - ref_custom) < 1.0e-12, f"Custom register_sub_de S2 mismatch: {got_custom} vs {ref_custom}"

        # (c) Pure deletion & insertion spans also honor non-default rms_min_scale
        del_floor_hi = score_pvvep07_indel_edit_numpy(
            wt_aa=wt, del_start=4, del_end=6, ins_aa=np.zeros(0, dtype=np.int64),
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma_small, site_weights=sw,
            hopfield_w=hop_w, hopfield_gamma_eff=hop_g, rms_min_scale=rms_floor,
        )
        del_floor_lo = score_pvvep07_indel_edit_numpy(
            wt_aa=wt, del_start=4, del_end=6, ins_aa=np.zeros(0, dtype=np.int64),
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma_small, site_weights=sw,
            hopfield_w=hop_w, hopfield_gamma_eff=hop_g, rms_min_scale=1.0e-3,
        )
        assert abs(del_floor_hi - del_floor_lo) > 1.0e-3

        ins_floor_hi = score_pvvep07_indel_edit_numpy(
            wt_aa=wt, del_start=4, del_end=4, ins_aa=np.array([2], dtype=np.int64),
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma_small, site_weights=sw,
            rms_min_scale=rms_floor,
        )
        ins_floor_lo = score_pvvep07_indel_edit_numpy(
            wt_aa=wt, del_start=4, del_end=4, ins_aa=np.array([2], dtype=np.int64),
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma_small, site_weights=sw,
            rms_min_scale=1.0e-3,
        )
        assert abs(ins_floor_hi - ins_floor_lo) > 1.0e-3

    def test_ast_py310_compatibility_and_zero_top_level_torch(self) -> None:
        pkg_root = Path(__file__).resolve().parents[1]
        py_files = sorted(pkg_root.rglob("*.py"))
        assert len(py_files) >= 8
        for pf in py_files:
            src = pf.read_text(encoding="utf-8")
            ast.parse(src, filename=str(pf), feature_version=(3, 10))

        code = (
            "import sys; "
            "import vep_train, vep_train.constants, vep_train.dataset, "
            "vep_train.verify_shards, vep_train.export_pvvep, vep_train.eval_disjoint_dev; "
            "assert 'torch' not in sys.modules, 'torch leaked at top-level import!'"
        )
        env_py = str(pkg_root.parent)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": env_py, "PATH": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Zero-torch check failed: {proc.stderr}"

    def test_pvvep06_unified_indel_loss_gradient_and_anticopy_mask(self) -> None:
        """INV-V60-TRAIN-2 + INV-V2-ANTI-COPY-3: w_unified_indel flows grads to indel+Potts & enforces anti_copy_mask."""
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards"
            specs = [(f"P{i:05d}", 36, i % 3, 256.0) for i in range(6)]
            _write_synthetic_pvvshd04_corpus(shard_dir, specs=specs, seed=6060)
            drop_cfg = ModalityDropoutConfig(msa_col_mask_prob=0.35, shallow_shell_drop_prob=0.5)

            with PvvshdCorpus(shard_dir) as corpus:
                views = [corpus[i] for i in range(min(4, len(corpus)))]

                # 1. Struct3dTowerV3 (compute_v2_tower_losses)
                s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(
                    hidden_dim=32, num_layers=1, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8
                )
                s3d_items = [
                    build_struct3d_v2_sample_numpy(
                        v, is_training=True, model_cfg=s3d_cfg, dropout_cfg=drop_cfg,
                        partner_dropout_prob=0.0, pocket_dropout_prob=0.0, rng=np.random.default_rng(100 + idx),
                    )
                    for idx, v in enumerate(views)
                ]
                s3d_batch = collate_struct3d_v2_batch(s3d_items)
                # Ensure valid bit-0 M->D & deep_msa_valid & HAS_MSA_COL on active sites
                s3d_batch["indel_hmm_valid"] = torch.full_like(s3d_batch["indel_hmm_valid"], 0x0F)
                s3d_batch["indel_hmm_trans"] = torch.full_like(s3d_batch["indel_hmm_trans"], 0.15)
                s3d_batch["deep_msa_valid"] = s3d_batch["res_mask"].clone()
                s3d_batch["deep_aa_target"] = torch.full_like(s3d_batch["deep_aa_target"], 1.0 / 20.0)
                s3d_batch["aux_site_flags"] = s3d_batch["aux_site_flags"] | int(ResidueAuxBits.HAS_MSA_COL)

                torch.manual_seed(6061)
                s3d_model = Struct3dTowerV3(s3d_cfg)
                out_s3d = s3d_model(s3d_batch, return_aux=False)
                lw_s3d_off = V2LossWeights.for_tower(IndependentTowerKind.STRUCT_3D)
                lw_s3d_on = replace(
                    lw_s3d_off,
                    w_potts_wt=0.0,
                    w_homolog_nll=0.0,
                    w_deep_msa_kl=0.0,
                    w_indel_hmm=0.0,
                    w_ins_aa=0.0,
                    w_gauge_l2=0.0,
                    w_h_l2=0.0,
                    w_j_l2=0.0,
                    w_unified_indel=1.0,
                )
                bd_off = compute_v2_tower_losses(out_s3d, s3d_batch, lw_s3d_off, tower_kind=IndependentTowerKind.STRUCT_3D)
                assert float(bd_off.unified_indel_loss.item()) == 0.0
                bd_on = compute_v2_tower_losses(out_s3d, s3d_batch, lw_s3d_on, tower_kind=IndependentTowerKind.STRUCT_3D)
                assert math.isfinite(float(bd_on.unified_indel_loss.item()))
                assert float(bd_on.unified_indel_loss.item()) > 0.0
                s3d_model.zero_grad()
                bd_on.total.backward()
                assert s3d_model.head_indel_hmm.weight.grad is not None
                assert float(s3d_model.head_indel_hmm.weight.grad.abs().sum().item()) > 0.0
                assert s3d_model.head_h.weight.grad is not None
                assert float(s3d_model.head_h.weight.grad.abs().sum().item()) > 0.0

                # 2. EvoTowerV4 (compute_evo_v4_losses, both packed & padded + anti_copy_mask exclusion!)
                evo_cfg = EvoTowerV4Config.for_hidden_dim(
                    hidden_dim=32, num_layers=1, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
                    use_gauss_dca_skip=False, use_priv3d_aux=False,
                )
                evo_items = [
                    build_evo_v4_sample_numpy(
                        v, is_training=True, model_cfg=evo_cfg, dropout_cfg=drop_cfg,
                        rng=np.random.default_rng(200 + idx), decoupled_masking=True, masked_view_prob=1.0,
                    )
                    for idx, v in enumerate(views)
                ]
                for pack_flag, collator in ((False, collate_evo_v4_batch), (True, collate_evo_v4_packed)):
                    evo_batch = collator(evo_items)
                    evo_batch["indel_hmm_valid"] = torch.full_like(evo_batch["indel_hmm_valid"], 0x0F)
                    evo_batch["indel_hmm_trans"] = torch.full_like(evo_batch["indel_hmm_trans"], 0.12)
                    evo_batch["deep_msa_valid"] = evo_batch["res_mask"].clone()
                    evo_batch["deep_aa_target"] = torch.full_like(evo_batch["deep_aa_target"], 1.0 / 20.0)
                    evo_batch["aux_site_flags"] = evo_batch["aux_site_flags"] | int(ResidueAuxBits.HAS_MSA_COL)
                    evo_batch["is_masked_view"] = torch.ones_like(evo_batch["is_masked_view"])

                    # (a) Strict anti_copy_mask exclusion: unmasked non-superres tokens -> exact 0 loss & 0 grad!
                    evo_batch_unmasked = dict(evo_batch)
                    evo_batch_unmasked["msa_col_masked"] = torch.zeros_like(evo_batch["msa_col_masked"])
                    evo_batch_unmasked["is_superres_tier"] = torch.zeros_like(evo_batch["is_superres_tier"])

                    torch.manual_seed(6062)
                    evo_model = EvoTowerV4(evo_cfg)
                    lw_evo_uni_only = V2LossWeights(
                        w_potts_wt=0.0,
                        wt_label_smoothing=0.0,
                        w_homolog_nll=0.0,
                        w_deep_msa_kl=0.0,
                        w_indel_hmm=0.0,
                        w_ins_aa=0.0,
                        w_unified_indel=1.0,
                        w_gauge_l2=0.0,
                        msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
                        w_aux_interface=0.0,
                        w_aux_func_sites=0.0,
                        w_aux_dynamics=0.0,
                        w_aux_pvtopo=0.0,
                        w_aux_phylo_rate=0.0,
                    )
                    out_unm = evo_model(evo_batch_unmasked, return_aux=False)
                    bd_unm = compute_evo_v4_losses(out_unm, evo_batch_unmasked, lw_evo_uni_only, decoupled_masking=True)
                    assert float(bd_unm.unified_indel_loss.item()) == 0.0, (
                        f"anti_copy_mask violation (packed={pack_flag}): got {float(bd_unm.unified_indel_loss.item())}"
                    )
                    evo_model.zero_grad()
                    bd_unm.total.backward()
                    hmm_g_unm = evo_model.head_indel_hmm.weight.grad
                    assert hmm_g_unm is None or float(hmm_g_unm.abs().sum().item()) == 0.0

                    # (b) With masked columns active -> positive finite loss & gradients to head_indel_hmm + head_h
                    evo_batch_masked = dict(evo_batch)
                    evo_batch_masked["msa_col_masked"] = evo_batch["res_mask"].clone()
                    out_msk = evo_model(evo_batch_masked, return_aux=False)
                    bd_msk = compute_evo_v4_losses(out_msk, evo_batch_masked, lw_evo_uni_only, decoupled_masking=True)
                    assert math.isfinite(float(bd_msk.unified_indel_loss.item()))
                    assert float(bd_msk.unified_indel_loss.item()) > 0.0
                    evo_model.zero_grad()
                    bd_msk.total.backward()
                    assert evo_model.head_indel_hmm.weight.grad is not None
                    assert float(evo_model.head_indel_hmm.weight.grad.abs().sum().item()) > 0.0
                    assert evo_model.head_h.weight.grad is not None
                    assert float(evo_model.head_h.weight.grad.abs().sum().item()) > 0.0

    def test_pvvep06_warm_start_2epoch_cpu_smoke_and_unified_mdi_dev_eval(self) -> None:
        """End-to-end 2-epoch (+ unfreeze ep3) CPU warm-start smoke test for Struct3dV3 & EvoV4 + UnifiedMdi dev eval."""
        from dataclasses import replace
        import shutil
        from vep_train.constants import PVVEP07_INDEL_MODE_UNIFIED_MDI
        from vep_train.evo_v5 import EVO_V5_MODEL_ARCH, EvoTowerV5, EvoTowerV5Config
        from vep_train.train_v2 import load_warm_start_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            shard_dir = td / "shards"
            specs = [(f"P{i:05d}", 36, 1 if i >= 8 else 0, 256.0) for i in range(10)]
            _write_synthetic_pvvshd04_corpus(shard_dir, specs=specs, seed=6099)

            # 1. Pretrain / save base checkpoints for Struct3dTowerV3 & EvoTowerV5
            s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(
                hidden_dim=32, num_layers=1, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8
            )
            evo_cfg = EvoTowerV5Config.for_hidden_dim(
                hidden_dim=32, num_layers=1, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
                use_gauss_dca_skip=False, use_priv3d_aux=True,
            )
            torch.manual_seed(6100)
            base_s3d = Struct3dTowerV3(s3d_cfg)
            base_evo = EvoTowerV5(evo_cfg)

            s3d_pre_ckpt = td / "pre_s3d.pt"
            evo_pre_ckpt = td / "pre_evo.pt"
            torch.save(
                {
                    "model_arch": STRUCT3D_V3_MODEL_ARCH,
                    "tower_kind": IndependentTowerKind.STRUCT_3D.value,
                    "epoch": 45,
                    "model_config": s3d_cfg.to_dict(),
                    "model_state_dict": base_s3d.state_dict(),
                    "ema_state_dict": base_s3d.state_dict(),
                },
                s3d_pre_ckpt,
            )
            torch.save(
                {
                    "model_arch": EVO_V5_MODEL_ARCH,
                    "tower_kind": IndependentTowerKind.EVO_V5.value,
                    "epoch": 45,
                    "model_config": evo_cfg.to_dict(),
                    "model_state_dict": base_evo.state_dict(),
                    "ema_state_dict": base_evo.state_dict(),
                },
                evo_pre_ckpt,
            )

            # Fail-closed check: mismatched architecture rejected by load_warm_start_checkpoint
            with self.assertRaises(ValueError):
                load_warm_start_checkpoint(
                    base_s3d,
                    evo_pre_ckpt,
                    tower_kind=IndependentTowerKind.STRUCT_3D,
                    model_cfg=s3d_cfg,
                )

            # 2. Run 3-epoch CPU warm-start (head_warmup_epochs=2 -> ep1/2 at 0.1x backbone LR, ep3 at 1.0x)
            cpu_drop = ModalityDropoutConfig(msa_col_mask_prob=0.25, shallow_shell_drop_prob=0.5)
            s3d_lw = replace(
                V2LossWeights.for_tower(IndependentTowerKind.STRUCT_3D),
                w_indel_hmm=1.0,
                w_ins_aa=0.5,
                w_unified_indel=0.25,
                w_aux_phys_ddg=0.1,
            )
            s3d_tcfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=3,
                lr=1.0e-3,
                lr_min=2.0e-5,
                warmup_steps=0,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=6101,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=cpu_drop,
                loss_weights=s3d_lw,
                optimizer_kind="adamw",
                scheduler_kind="cosine",
                warm_start_ckpt=str(s3d_pre_ckpt),
                head_warmup_epochs=2,
            )
            s3d_out = td / "warm_s3d"
            s3d_res = train_v2_model(
                shards_dir=shard_dir,
                out_dir=s3d_out,
                model_cfg=s3d_cfg,
                train_cfg=s3d_tcfg,
                device=torch.device("cpu"),
                warm_start_ckpt=s3d_pre_ckpt,
            )
            assert s3d_res["epochs_completed"] == 3
            assert s3d_res["warm_start"] is not None
            assert s3d_res["warm_start"]["weights_source"] == "ema"
            s3d_rows = [json.loads(line) for line in (s3d_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(s3d_rows) == 3
            for r in s3d_rows:
                assert math.isfinite(r["train_loss"])
                assert math.isfinite(r["train_terms"]["unified_indel_loss"])
                assert r["eval"] is not None and "val_unified_indel_loss" in r["eval"]
            assert abs((s3d_rows[0]["backbone_lr"] / s3d_rows[0]["lr"]) - 0.1) < 1.0e-6
            assert abs((s3d_rows[1]["backbone_lr"] / s3d_rows[1]["lr"]) - 0.1) < 1.0e-6
            assert abs((s3d_rows[2]["backbone_lr"] / s3d_rows[2]["lr"]) - 1.0) < 1.0e-6

            evo_lw = replace(
                V2LossWeights.for_tower(IndependentTowerKind.EVO_V5),
                w_indel_hmm=1.0,
                w_ins_aa=0.5,
                w_unified_indel=0.25,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
            )
            evo_tcfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.EVO_V5,
                val_fold=1,
                epochs=3,
                lr=1.0e-3,
                lr_min=2.0e-5,
                warmup_steps=0,
                eval_every=1,
                dev_eval_epochs=(),
                amp="none",
                num_workers=0,
                seed=6102,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                dropout_cfg=cpu_drop,
                loss_weights=evo_lw,
                optimizer_kind="muon",
                scheduler_kind="cosine",
                pack_tokens=True,
                pack_pad_multiple=64,
                warm_start_ckpt=str(evo_pre_ckpt),
                head_warmup_epochs=2,
            )
            evo_out = td / "warm_evo"
            evo_res = train_v2_model(
                shards_dir=shard_dir,
                out_dir=evo_out,
                model_cfg=evo_cfg,
                train_cfg=evo_tcfg,
                device=torch.device("cpu"),
                warm_start_ckpt=evo_pre_ckpt,
            )
            assert evo_res["epochs_completed"] == 3
            assert evo_res["warm_start"] is not None
            evo_rows = [json.loads(line) for line in (evo_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(evo_rows) == 3
            for r in evo_rows:
                assert math.isfinite(r["train_loss"])
                assert math.isfinite(r["train_terms"]["unified_indel_loss"])
                assert r["eval"] is not None and "val_unified_indel_loss" in r["eval"]
            assert abs((evo_rows[0]["backbone_lr"] / evo_rows[0]["lr"]) - 0.1) < 1.0e-6
            assert abs((evo_rows[1]["backbone_lr"] / evo_rows[1]["lr"]) - 0.1) < 1.0e-6
            assert abs((evo_rows[2]["backbone_lr"] / evo_rows[2]["lr"]) - 1.0) < 1.0e-6

            # 3. Export warm-started dual-tower PVVEP07 binary with default_indel_mode="unified_mdi" & run eval_disjoint_dev
            out_bin = td / "pvvep06_warm.pvvep"
            meta = export_pvvep07_binary(
                struct3d_checkpoints=[s3d_out / "best.pt"],
                evo_checkpoints=[evo_out / "best.pt"],
                out_path=out_bin,
                default_indel_mode="unified_mdi",
                parity_tol=5.0e-5,
            )
            assert meta["default_indel_mode"] == PVVEP07_INDEL_MODE_UNIFIED_MDI

            # Build minimal synthetic dev_dir with s669, clinvar, and indels_dev.csv pointing to our pvvshd04 shards
            dev_dir = td / "dev_v3_syn"
            dev_dir.mkdir(parents=True)
            shutil.copytree(shard_dir, dev_dir / "pvvshd04")
            (dev_dir / "manifest.json").write_text(
                json.dumps({"pvvshd01_shards_dir": "pvvshd04", "max_id_to_proteingym_overall": 0.15}),
                encoding="utf-8",
            )
            from vep_train.constants import AA_ALPHABET

            with PvvshdCorpus(shard_dir) as corpus:
                prots = []
                s669_rows = []
                clin_rows = []
                indel_rows = []
                for i in range(min(4, len(corpus))):
                    v = corpus[i]
                    acc = v.accession
                    seq = "".join(AA_ALPHABET[int(a)] for a in v.aa_u8)
                    axis = "s669" if i < 2 else "clinvar"
                    prots.append(f"{acc},{axis},G{i},P{i:05d},{len(seq)},1,1,fold_1_val,1,0.1,1,0.1")
                    if axis == "s669":
                        for pos0 in (5, 10, 15, 20):
                            wt_c = seq[pos0]
                            mut_c = AA_ALPHABET[(AA_ALPHABET.index(wt_c) + 1) % 20]
                            s669_rows.append(f"{acc},{wt_c},{pos0 + 1},{mut_c},{float(pos0) * 0.1:.3f}")
                    else:
                        for idx_c, pos0 in enumerate((6, 11, 16, 21)):
                            wt_c = seq[pos0]
                            mut_c = AA_ALPHABET[(AA_ALPHABET.index(wt_c) + 2) % 20]
                            clin_rows.append(f"{acc},G{i},{wt_c},{pos0 + 1},{mut_c},{idx_c % 2},2")
                    # Add 4 in-frame indels (2 deletions, 1 insertion, 1 delins)
                    indel_rows.append(f"{acc},G{i},4,5,,0,deletion")
                    indel_rows.append(f"{acc},G{i},10,12,,1,deletion")
                    indel_rows.append(f"{acc},G{i},15,15,AG,0,insertion")
                    indel_rows.append(f"{acc},G{i},20,22,W,1,delins")

            (dev_dir / "dev_proteins.csv").write_text(
                "accession,axis,gene_or_protein,uniprot_ac,seq_len,has_3d,has_msa,pvvshd01_fold,is_fold_held_out,max_id_to_train_folds,is_unseen_strict,max_id_to_proteingym\n"
                + "\n".join(prots) + "\n",
                encoding="utf-8",
            )
            (dev_dir / "s669_disjoint.csv").write_text(
                "accession,wt_aa,pos_1based,mut_aa,ddg_exp\n" + "\n".join(s669_rows) + "\n",
                encoding="utf-8",
            )
            (dev_dir / "clinvar_disjoint_50.csv").write_text(
                "accession,gene,wt_aa,pos_1based,mut_aa,label,star_tier\n" + "\n".join(clin_rows) + "\n",
                encoding="utf-8",
            )
            (dev_dir / "indels_dev.csv").write_text(
                "accession,gene,del_start,del_end,ins_aa,clinvar_label,indel_kind\n" + "\n".join(indel_rows) + "\n",
                encoding="utf-8",
            )

            rep = evaluate_disjoint_dev(dev_dir=dev_dir, pvvep_path=out_bin)
            assert rep["model"]["default_indel_mode"] == PVVEP07_INDEL_MODE_UNIFIED_MDI
            assert rep["model"]["eval_indel_mode"] == "unified_mdi"
            for r_name in ("3d_only", "msa_only", "3d_plus_msa"):
                reg = rep["regimes"][r_name]
                usd = reg["unified_scale_diagnostics"]
                assert usd["indel_mode"] == "unified_mdi"
                assert usd["substitution_quantiles"]["count"] > 0
                assert math.isfinite(usd["substitution_quantiles"]["q50"])
                assert usd["del1_quantiles"]["count"] > 0
                assert math.isfinite(usd["del1_quantiles"]["q50"])
                ind = reg["indels_dev"]
                assert ind["indel_mode"] == "unified_mdi"
                assert ind["num_variants"] == 16
                assert ind["auroc_pooled"] is not None and math.isfinite(ind["auroc_pooled"])
                assert ind["spearman_pooled"] is not None and math.isfinite(ind["spearman_pooled"])

    def test_pvvep06_warm_start_crash_resume_mid_and_post_head_warmup(self) -> None:
        """Crash-resume (--resume last.pt) on warm-started runs preserves split param groups & 0.1x -> 1.0x LR transition."""
        from dataclasses import replace
        from vep_train.model_v2 import EVO_V4_MODEL_ARCH

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            shard_dir = td / "shards"
            specs = [(f"P{i:05d}", 36, 1 if i >= 8 else 0, 256.0) for i in range(10)]
            _write_synthetic_pvvshd04_corpus(shard_dir, specs=specs, seed=6200)
            cpu_drop = ModalityDropoutConfig(msa_col_mask_prob=0.25, shallow_shell_drop_prob=0.5)

            # Test BOTH AdamW (Struct3dTowerV3) and MuonWithAdamW (EvoTowerV4)
            cases = [
                (
                    "s3d_adamw",
                    IndependentTowerKind.STRUCT_3D,
                    STRUCT3D_V3_MODEL_ARCH,
                    Struct3dTowerV3Config.for_hidden_dim(
                        hidden_dim=32, num_layers=1, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8
                    ),
                    "adamw",
                    False,
                    replace(V2LossWeights.for_tower(IndependentTowerKind.STRUCT_3D), w_unified_indel=0.25),
                ),
                (
                    "evo_muon",
                    IndependentTowerKind.EVO_V4,
                    EVO_V4_MODEL_ARCH,
                    EvoTowerV4Config.for_hidden_dim(
                        hidden_dim=32, num_layers=1, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
                        use_gauss_dca_skip=False, use_priv3d_aux=False,
                    ),
                    "muon",
                    True,
                    replace(
                        V2LossWeights.for_tower(IndependentTowerKind.EVO_V4),
                        w_unified_indel=0.25,
                        w_aux_interface=0.0,
                        w_aux_func_sites=0.0,
                        w_aux_dynamics=0.0,
                        w_aux_pvtopo=0.0,
                        w_aux_phylo_rate=0.0,
                    ),
                ),
            ]
            for tag, tower_kind, arch_str, mcfg, opt_kind, pack_flag, lw in cases:
                with self.subTest(case=tag):
                    torch.manual_seed(6201)
                    base_model = Struct3dTowerV3(mcfg) if tower_kind is IndependentTowerKind.STRUCT_3D else EvoTowerV4(mcfg)
                    pre_ckpt = td / f"pre_{tag}.pt"
                    torch.save(
                        {
                            "model_arch": arch_str,
                            "tower_kind": tower_kind.value,
                            "epoch": 45,
                            "model_config": mcfg.to_dict(),
                            "model_state_dict": base_model.state_dict(),
                            "ema_state_dict": base_model.state_dict(),
                        },
                        pre_ckpt,
                    )
                    run_dir = td / f"run_{tag}"

                    # Stage 1: Warm-start for 1 epoch (with head_warmup_epochs=2 -> mid-warmup)
                    cfg_ep1 = V2TrainConfig(
                        tower_kind=tower_kind,
                        val_fold=1,
                        epochs=1,
                        lr=1.0e-3,
                        lr_min=2.0e-5,
                        warmup_steps=0,
                        eval_every=1,
                        dev_eval_epochs=(),
                        amp="none",
                        num_workers=0,
                        seed=6202,
                        batch=TokenBatchConfig(max_tokens=1024, max_batch_size=4, eval_max_tokens=1024),
                        dropout_cfg=cpu_drop,
                        loss_weights=lw,
                        optimizer_kind=opt_kind,
                        scheduler_kind="cosine",
                        pack_tokens=pack_flag,
                        pack_pad_multiple=64,
                        warm_start_ckpt=str(pre_ckpt),
                        head_warmup_epochs=2,
                    )
                    res1 = train_v2_model(
                        shards_dir=shard_dir,
                        out_dir=run_dir,
                        model_cfg=mcfg,
                        train_cfg=cfg_ep1,
                        device=torch.device("cpu"),
                        warm_start_ckpt=pre_ckpt,
                    )
                    assert res1["epochs_completed"] == 1

                    # Stage 2: Resume mid-warmup (epoch 1 -> 2, warm_start_ckpt=None on resume!)
                    cfg_ep2 = replace(cfg_ep1, epochs=2, warm_start_ckpt=None)
                    res2 = train_v2_model(
                        shards_dir=shard_dir,
                        out_dir=run_dir,
                        model_cfg=mcfg,
                        train_cfg=cfg_ep2,
                        device=torch.device("cpu"),
                        resume_path=run_dir / "last.pt",
                    )
                    assert res2["epochs_completed"] == 2
                    rows2 = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                    assert len(rows2) == 2
                    assert abs((rows2[0]["backbone_lr"] / rows2[0]["lr"]) - 0.1) < 1.0e-6
                    assert abs((rows2[1]["backbone_lr"] / rows2[1]["lr"]) - 0.1) < 1.0e-6

                    # Stage 3: Resume post-warmup (epoch 2 -> 3, verifying smooth transition to 1.0x backbone LR!)
                    cfg_ep3 = replace(cfg_ep1, epochs=3, warm_start_ckpt=None)
                    res3 = train_v2_model(
                        shards_dir=shard_dir,
                        out_dir=run_dir,
                        model_cfg=mcfg,
                        train_cfg=cfg_ep3,
                        device=torch.device("cpu"),
                        resume_path=run_dir / "last.pt",
                    )
                    assert res3["epochs_completed"] == 3
                    rows3 = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                    assert len(rows3) == 3
                    assert abs((rows3[0]["backbone_lr"] / rows3[0]["lr"]) - 0.1) < 1.0e-6
                    assert abs((rows3[1]["backbone_lr"] / rows3[1]["lr"]) - 0.1) < 1.0e-6
                    assert abs((rows3[2]["backbone_lr"] / rows3[2]["lr"]) - 1.0) < 1.0e-6
                    for r in rows3:
                        assert math.isfinite(r["train_loss"])
                        assert math.isfinite(r["train_terms"]["unified_indel_loss"])

    def test_pvvep06_unified_indel_insertion_grad_packed_boundary_and_anticopy(self) -> None:
        """1-site insertion SmoothL1: grads to ch 0/2/3 + right neighbor, zero packed cross-protein bleed, anti_copy."""
        from vep_train.model_v2 import (
            _compute_same_protein_right_idx_packed,
            _compute_same_protein_right_idx_padded,
            _compute_unified_mdi_1site_indel_loss,
        )

        # 1. Direct packed boundary & gradient test: 2 proteins packed [0..5) and [5..10) + 2 tail pad slots [10..12)
        n_pad = 12
        res_mask = torch.tensor([True] * 10 + [False] * 2, dtype=torch.bool)
        batch_id = torch.tensor([0] * 5 + [1] * 5 + [2] * 2, dtype=torch.long)
        right_packed = _compute_same_protein_right_idx_packed(res_mask, batch_id)
        assert right_packed.tolist() == [1, 2, 3, 4, 4, 6, 7, 8, 9, 9, 10, 11]

        # Padded boundary check with varying protein lengths (L0=3, L1=5)
        rm_pad = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]], dtype=torch.bool
        )
        right_pad = _compute_same_protein_right_idx_padded(rm_pad)
        assert right_pad.tolist() == [[1, 2, 2, 3, 4], [1, 2, 3, 4, 4]]

        torch.manual_seed(6300)
        hmm_logits = torch.randn((n_pad, 4), dtype=torch.float32, requires_grad=True)
        wt_cond = torch.randn((n_pad, 20), dtype=torch.float32, requires_grad=True)
        sigma_t = torch.full((n_pad,), 1.8, dtype=torch.float32)
        wt_aa = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 20], dtype=torch.long)
        hmm_raw = torch.full((n_pad, 4), 0.15, dtype=torch.float32)
        hmm_raw[:, 2] = 0.08
        hmm_raw[:, 3] = 0.35
        hmm_valid = torch.full((n_pad,), 0x0F, dtype=torch.long)
        deep_aa = torch.softmax(torch.randn((n_pad, 20), dtype=torch.float32), dim=-1)
        deep_v = res_mask.clone()

        # (a) Active ONLY at interior site i=2 (right=3): verify grads flow to hmm ch 0, 2, 3 AND wt_cond[2] & wt_cond[3]!
        base_ok_int = torch.zeros((n_pad,), dtype=torch.bool)
        base_ok_int[2] = True
        loss_int = _compute_unified_mdi_1site_indel_loss(
            indel_hmm_logits=hmm_logits,
            wt_cond=wt_cond,
            sigma_t=sigma_t,
            wt_aa=wt_aa,
            indel_hmm_raw=hmm_raw,
            indel_hmm_valid=hmm_valid,
            deep_aa_raw=deep_aa,
            indel_base_ok=base_ok_int,
            deep_v=deep_v,
            right_idx=right_packed,
        )
        assert math.isfinite(float(loss_int.item())) and float(loss_int.item()) > 0.0
        loss_int.backward()
        assert hmm_logits.grad is not None and wt_cond.grad is not None
        # Channels 0 (p_MD), 2 (p_MI), 3 (p_II) must have non-zero grad at site 2; channel 1 (p_DD) must be 0!
        assert float(hmm_logits.grad[2, 0].abs().item()) > 0.0
        assert float(hmm_logits.grad[2, 1].abs().item()) == 0.0
        assert float(hmm_logits.grad[2, 2].abs().item()) > 0.0
        assert float(hmm_logits.grad[2, 3].abs().item()) > 0.0
        # Site i=2 receives cond_logits grad from 1-site deletion; right neighbor i=3 and i=4 must be 0
        # because `- c_junc` is dropped on insertions (`INV-V70-UNIT-HOMOGENEITY-1`).
        assert float(wt_cond.grad[2].abs().sum().item()) > 0.0
        assert float(wt_cond.grad[3].abs().sum().item()) == 0.0
        assert float(wt_cond.grad[4].abs().sum().item()) == 0.0

        # (b) Active ONLY at protein-0 boundary site i=4 (next index 5 is protein 1!): ZERO bleed into index 5!
        hmm_logits.grad = None
        wt_cond.grad = None
        base_ok_bnd = torch.zeros((n_pad,), dtype=torch.bool)
        base_ok_bnd[4] = True
        loss_bnd = _compute_unified_mdi_1site_indel_loss(
            indel_hmm_logits=hmm_logits,
            wt_cond=wt_cond,
            sigma_t=sigma_t,
            wt_aa=wt_aa,
            indel_hmm_raw=hmm_raw,
            indel_hmm_valid=hmm_valid,
            deep_aa_raw=deep_aa,
            indel_base_ok=base_ok_bnd,
            deep_v=deep_v,
            right_idx=right_packed,
        )
        loss_bnd.backward()
        assert wt_cond.grad is not None
        assert float(wt_cond.grad[4].abs().sum().item()) > 0.0
        assert float(wt_cond.grad[5].abs().sum().item()) == 0.0, "Packed boundary bled gradient into next protein!"

        # Perturbing protein-1 index 5 targets/logits must leave protein-0 boundary loss bit-identical
        deep_aa_pert = deep_aa.clone()
        deep_aa_pert[5] = torch.full((20,), 1.0 / 20.0)
        wt_cond_pert = wt_cond.detach().clone()
        wt_cond_pert[5] = wt_cond_pert[5] * -7.0 + 3.0
        loss_bnd_pert = _compute_unified_mdi_1site_indel_loss(
            indel_hmm_logits=hmm_logits.detach(),
            wt_cond=wt_cond_pert,
            sigma_t=sigma_t,
            wt_aa=wt_aa,
            indel_hmm_raw=hmm_raw,
            indel_hmm_valid=hmm_valid,
            deep_aa_raw=deep_aa_pert,
            indel_base_ok=base_ok_bnd,
            deep_v=deep_v,
            right_idx=right_packed,
        )
        self.assertAlmostEqual(float(loss_bnd.item()), float(loss_bnd_pert.item()), places=6)

        # 2. EvoTowerV4 end-to-end: anti_copy_mask blocks BOTH deletion & insertion channels (0, 2, 3) when unmasked,
        #    and enables non-zero grads to channels 0, 2, 3 when masked.
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards"
            specs = [(f"P{i:05d}", 32, 0, 256.0) for i in range(4)]
            _write_synthetic_pvvshd04_corpus(shard_dir, specs=specs, seed=6301)
            drop_cfg = ModalityDropoutConfig(msa_col_mask_prob=0.35, shallow_shell_drop_prob=0.5)
            evo_cfg = EvoTowerV4Config.for_hidden_dim(
                hidden_dim=32, num_layers=1, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
                use_gauss_dca_skip=False, use_priv3d_aux=False,
            )
            with PvvshdCorpus(shard_dir) as corpus:
                evo_items = [
                    build_evo_v4_sample_numpy(
                        corpus[i], is_training=True, model_cfg=evo_cfg, dropout_cfg=drop_cfg,
                        rng=np.random.default_rng(300 + i), decoupled_masking=True, masked_view_prob=1.0,
                    )
                    for i in range(3)
                ]
            batch_pk = collate_evo_v4_packed(evo_items, pad_multiple=64)
            batch_pk["indel_hmm_valid"] = torch.full_like(batch_pk["indel_hmm_valid"], 0x0F)
            batch_pk["indel_hmm_trans"] = torch.full_like(batch_pk["indel_hmm_trans"], 0.14)
            batch_pk["deep_msa_valid"] = batch_pk["res_mask"].clone()
            batch_pk["deep_aa_target"] = torch.full_like(batch_pk["deep_aa_target"], 1.0 / 20.0)
            batch_pk["aux_site_flags"] = batch_pk["aux_site_flags"] | int(ResidueAuxBits.HAS_MSA_COL)
            batch_pk["is_masked_view"] = torch.ones_like(batch_pk["is_masked_view"])

            lw_uni = V2LossWeights(
                w_potts_wt=0.0,
                wt_label_smoothing=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=0.0,
                w_indel_hmm=0.0,
                w_ins_aa=0.0,
                w_unified_indel=1.0,
                w_gauge_l2=0.0,
                msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
            )
            torch.manual_seed(6302)
            evo_model = EvoTowerV4(evo_cfg)

            # Unmasked non-superres: strict zero loss & zero grad on all HMM channels
            b_unm = dict(batch_pk)
            b_unm["msa_col_masked"] = torch.zeros_like(batch_pk["msa_col_masked"])
            b_unm["is_superres_tier"] = torch.zeros_like(batch_pk["is_superres_tier"])
            out_unm = evo_model(b_unm, return_aux=False)
            bd_unm = compute_evo_v4_losses(out_unm, b_unm, lw_uni, decoupled_masking=True)
            assert float(bd_unm.unified_indel_loss.item()) == 0.0
            evo_model.zero_grad()
            bd_unm.total.backward()
            g_unm = evo_model.head_indel_hmm.weight.grad
            assert g_unm is None or float(g_unm.abs().sum().item()) == 0.0

            # Masked columns: non-zero gradients on channels 0, 2, 3 (and zero on channel 1!)
            b_msk = dict(batch_pk)
            b_msk["msa_col_masked"] = batch_pk["res_mask"].clone()
            out_msk = evo_model(b_msk, return_aux=False)
            bd_msk = compute_evo_v4_losses(out_msk, b_msk, lw_uni, decoupled_masking=True)
            assert float(bd_msk.unified_indel_loss.item()) > 0.0
            evo_model.zero_grad()
            bd_msk.total.backward()
            g_w = evo_model.head_indel_hmm.weight.grad
            assert g_w is not None
            assert float(g_w[0].abs().sum().item()) > 0.0
            assert float(g_w[1].abs().sum().item()) == 0.0
            assert float(g_w[2].abs().sum().item()) > 0.0
            assert float(g_w[3].abs().sum().item()) > 0.0

        # 3. Verify Bayesian Laplace target floors (1e-3 HMM, 5e-3 deep AA) & unsaturated target margin m_i_msa
        from vep_train.constants import (
            PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS,
            PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS,
        )

        # Single valid site with raw p_MD=p_MI=0.0, one-hot P_deep(wt)=1.0 (others 0.0), and bits 0+2 valid (del only)
        one_hmm_logits = torch.zeros((1, 4), dtype=torch.float32)  # p_MD=p_MM=1/3 -> log(p_MD/p_MM) == 0
        one_wt_cond = torch.zeros((1, 20), dtype=torch.float32)  # m_i_pred == 0
        one_sigma = torch.ones((1,), dtype=torch.float32)
        one_wt = torch.tensor([0], dtype=torch.long)
        one_hmm_raw = torch.zeros((1, 4), dtype=torch.float32)  # raw p_MD=p_MI==0 -> clamped to 1e-3, q_MM=1-2e-3
        one_hmm_valid = torch.tensor([5], dtype=torch.long)  # bits 0+2 -> unbiased 3-way simplex deletion check
        one_deep = torch.zeros((1, 20), dtype=torch.float32)
        one_deep[0, 0] = 1.0  # one-hot at WT -> others clamped to 5e-3
        one_mask = torch.tensor([True], dtype=torch.bool)
        one_right = torch.tensor([0], dtype=torch.long)

        loss_lap = _compute_unified_mdi_1site_indel_loss(
            indel_hmm_logits=one_hmm_logits,
            wt_cond=one_wt_cond,
            sigma_t=one_sigma,
            wt_aa=one_wt,
            indel_hmm_raw=one_hmm_raw,
            indel_hmm_valid=one_hmm_valid,
            deep_aa_raw=one_deep,
            indel_base_ok=one_mask,
            deep_v=one_mask,
            right_idx=one_right,
        )
        # Expected target under `INV-V70-UNBIASED-INS-MASK-1` (`ins_mask = both_m_obs`, `has_ii = False`):
        # - Deletion target: log(1e-3 / (1 - 2e-3)) - (log(1.0) - (19/20)*log(5e-3))
        # - Insertion open target: log(1e-3 / (1 - 2e-3)) (no `bit_ii` gating bias!)
        t_hmm = PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS
        t_deep = PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS
        expected_m_msa = math.log(1.0) - (19.0 / 20.0) * math.log(t_deep)
        expected_ins_tgt = math.log(t_hmm / (1.0 - 2.0 * t_hmm))
        expected_del_tgt = expected_ins_tgt - expected_m_msa
        expected_del_sl1 = abs(0.0 - expected_del_tgt) - 0.5  # |diff| > beta=1.0
        expected_ins_sl1 = abs(0.0 - expected_ins_tgt) - 0.5  # |diff| > beta=1.0
        expected_smooth_l1 = 0.5 * (expected_del_sl1 + expected_ins_sl1)
        self.assertAlmostEqual(float(loss_lap.item()), expected_smooth_l1, places=4)
        # Verify m_i_msa exceeds ln(20) ~= 2.996 (unsaturated ~5.033) and target is NOT spiked to -13.82!
        assert expected_m_msa > 5.0
        assert expected_del_tgt > -12.5

    def test_v71_indel_hmm_and_ins_aa_supervise_unmasked_columns_while_deep_kl_keeps_anticopy(self) -> None:
        """INV-V71-INDEL-UNMASKED-SCOPE-1: `indel_hmm_bce` and `ins_aa_kl` MUST supervise unmasked
        full-depth columns (their targets are absent from `node_feat`) so inference is in-distribution,
        while `deep_msa_kl` and `unified_indel_loss` strictly preserve `anti_copy`."""
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards"
            specs = [(f"P{i:05d}", 32, 0, 256.0) for i in range(3)]
            _write_synthetic_pvvshd04_corpus(shard_dir, specs=specs, seed=7101)
            drop_cfg = ModalityDropoutConfig(msa_col_mask_prob=0.15, shallow_shell_drop_prob=0.5)
            evo_cfg = EvoTowerV4Config.for_hidden_dim(
                hidden_dim=32, num_layers=1, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
                use_gauss_dca_skip=False, use_priv3d_aux=False,
            )
            with PvvshdCorpus(shard_dir) as corpus:
                evo_items = [
                    build_evo_v4_sample_numpy(
                        corpus[i], is_training=True, model_cfg=evo_cfg, dropout_cfg=drop_cfg,
                        rng=np.random.default_rng(710 + i), decoupled_masking=True, masked_view_prob=0.0,
                    )
                    for i in range(2)
                ]
            batch_pk = collate_evo_v4_packed(evo_items, pad_multiple=64)
            batch_pk["indel_hmm_valid"] = torch.full_like(batch_pk["indel_hmm_valid"], 0x0F)
            batch_pk["indel_hmm_trans"] = torch.full_like(batch_pk["indel_hmm_trans"], 0.10)
            batch_pk["indel_ins_aa_u8"] = torch.full_like(batch_pk["indel_ins_aa_u8"], 20)
            batch_pk["deep_msa_valid"] = batch_pk["res_mask"].clone()
            batch_pk["deep_aa_target"] = torch.full_like(batch_pk["deep_aa_target"], 1.0 / 20.0)
            batch_pk["aux_site_flags"] = batch_pk["aux_site_flags"] | int(ResidueAuxBits.HAS_MSA_COL)
            # Fully unmasked, non-superres, non-masked-view batch (exact inference distribution)
            batch_pk["msa_col_masked"] = torch.zeros_like(batch_pk["msa_col_masked"])
            batch_pk["is_superres_tier"] = torch.zeros_like(batch_pk["is_superres_tier"])
            batch_pk["is_masked_view"] = torch.zeros_like(batch_pk["is_masked_view"])

            lw = V2LossWeights(
                w_potts_wt=0.0,
                wt_label_smoothing=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=1.0,
                w_indel_hmm=0.50,
                w_ins_aa=0.25,
                w_unified_indel=1.0,
                w_gauge_l2=0.0,
                msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
            )
            torch.manual_seed(7102)
            evo_model = EvoTowerV4(evo_cfg)
            out = evo_model(batch_pk, return_aux=False)
            bd = compute_evo_v4_losses(out, batch_pk, lw, decoupled_masking=True)
            assert float(bd.deep_msa_kl.item()) == 0.0
            assert float(bd.unified_indel_loss.item()) == 0.0
            assert float(bd.indel_hmm_bce.item()) > 0.0
            assert float(bd.ins_aa_kl.item()) > 0.0
            evo_model.zero_grad()
            bd.total.backward()
            assert evo_model.head_indel_hmm.weight.grad is not None
            assert float(evo_model.head_indel_hmm.weight.grad.abs().sum().item()) > 0.0
            assert evo_model.head_ins_aa.weight.grad is not None
            assert float(evo_model.head_ins_aa.weight.grad.abs().sum().item()) > 0.0


if __name__ == "__main__":
    unittest.main()
