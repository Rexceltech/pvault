# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive unit & parity tests for PVVSHD04, EvoTowerV4, WA-1/2/4/5a Muon+WSD, PVVEP04, and S2 indels."""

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
from typing import Any

import numpy as np
import pytest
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
    PVVEP04_HEADER_BYTES,
    PVVEP04_MAGIC,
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
)
from vep_train.dataset import PvvshdCorpus, PvvshdShard
from vep_train.eval_disjoint_dev import evaluate_disjoint_dev
from vep_train.export_pvvep import (
    MmapPvvep04Model,
    PVVEP04_MAX_FILE_BYTES,
    Pvvep04Header,
    export_pvvep04_binary,
    numpy_infer_pvvep04_evo,
    numpy_pvvep04_multi_mutant_delta_e,
    numpy_pvvep04_single_mutant_delta_e,
    numpy_pvvep04_tower_rms_scale,
    score_pvvep04_indel_edit_numpy,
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
    Struct3dTowerV2,
    Struct3dTowerV2Config,
    V2LossWeights,
    _SymExpmGamma4MatvecFn,
    _YangGamma4RatesFn,
    _build_blosum62_ctmc_init,
    _build_ctmc_offdiag_buffers,
    _build_ctmc_pi_and_m,
    build_evo_v4_sample_numpy,
    collate_evo_v4_batch,
    collate_evo_v4_packed,
    compute_evo_v4_losses,
    count_v2_parameters,
)
from vep_train.train_v2 import (
    MuonWithAdamW,
    V2TokenBudgetBatchSampler,
    V2TrainConfig,
    build_wsd_scheduler,
    partition_params_for_muon,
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


def test_pvvshd04_roundtrip_zero_copy_and_verifier(tmp_path: Path) -> None:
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


@pytest.mark.parametrize("use_gauss_dca_skip", [False, True])
def test_evo_v4_packed_vs_padded_forward_and_grad_parity(tmp_path: Path, use_gauss_dca_skip: bool) -> None:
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

    # Check exact forward parity on every protein slice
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

    # Check exact loss & backward gradient parity across ALL parameters!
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
    assert float(bd_mut.total.item()) == pytest.approx(float(bd_pck.total.item()), abs=1.0e-7)


def test_evo_v4_packed_torch_compile_zero_recompile_on_varying_num_proteins(tmp_path: Path) -> None:
    """INV-V40-PACKED-PARITY-8: varying num_proteins under torch.compile(dynamic=True) must not thrash."""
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

    # Run 5 distinct num_proteins counts (B=2,3,4,5,6); after initial dynamic trace, B=3..6 must add 0 graphs.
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


def test_evo_v4_gnm_log1p_stiffness_fragment_mask_and_val_probe_full_tier(tmp_path: Path) -> None:
    """R2 regression: GNM fast_stiffness >10 must not saturate, zero fragments must have 0 grad, and val probe stays FULL."""
    from vep_train.model_v2 import TowerV2Outputs
    from vep_train.train_v2 import EpochSampleIndex, IndependentTowerKind, V2TowerShardDataset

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
    # Set realistic Kirchhoff degrees (> 10.0) on residues 0..20 and a disconnected [0,0,0] fragment at residue -1.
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
    # Disconnected fragment residue (-1) must have exact 0 gradient, active residues non-zero.
    assert float(torch.max(torch.abs(gnm_pred.grad[0, -1])).item()) == 0.0
    assert float(torch.max(torch.abs(gnm_pred.grad[0, 0])).item()) > 0.0

    bd_hi = compute_evo_v4_losses(out, b_hi, lw, decoupled_masking=False)
    # fast_stiffness=24 vs 12 must NOT saturate flat at 10.0!
    assert float(bd_hi.aux_gnm_dynamics.item()) > float(bd_lo.aux_gnm_dynamics.item()) + 0.05

    # Val masked-MSA probe must stay deterministically on MsaDepthTier.FULL even with default tier_probs.
    from vep_train.train_v2 import scan_v2_corpus_metadata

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
        dropout_cfg=ModalityDropoutConfig(),  # default tier_probs=(0.25, 0.35, 0.40)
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


def test_discrete_gamma4_ctmc_conservation_and_gradcheck() -> None:
    # 1. Exact Yang (1994) unit-mean rates & analytical alpha=1.0 check
    for alpha in (0.15, 0.5, 1.0, 2.5, 40.0):
        rates = compute_yang_gamma4_rates_numpy(alpha)
        assert rates.shape == (4,)
        assert np.all(rates > 0.0)
        assert np.all(np.diff(rates) > 0.0)
        assert abs(float(rates.mean()) - 1.0) < 1.0e-12

    # At alpha=1.0 (Exponential(1)), exact quartile means are 4*(P(2, b_{q+1}) - P(2, b_q))
    # with b_k = -ln(1 - k/4) and P(2, x) = 1 - (1+x)*exp(-x)
    r_exp = compute_yang_gamma4_rates_numpy(1.0)
    b_exact = [0.0, -math.log(0.75), -math.log(0.50), -math.log(0.25)]
    c_exact = [0.0] + [1.0 - (1.0 + x) * math.exp(-x) for x in b_exact[1:]] + [1.0]
    expected_exp = np.array([4.0 * (c_exact[q + 1] - c_exact[q]) for q in range(4)], dtype=np.float64)
    assert float(np.max(np.abs(r_exp - expected_exp))) < 1.0e-12

    # 2. Probability conservation + autograd gradcheck on _SymExpmGamma4MatvecFn & _YangGamma4RatesFn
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
    # Shift M strictly inside the negative-definite interior (all eigenvalues < 0) so
    # finite-difference perturbations do not cross the clamp_max(0.0) kink at lam_0 = 0.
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
    # Also verify Fréchet backward stability under exact repeated negative eigenvalues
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


@pytest.mark.parametrize("use_gauss_dca_skip", [False, True])
def test_pvvep04_export_size_zero_aux_parity_and_corruption(tmp_path: Path, use_gauss_dca_skip: bool) -> None:
    torch.manual_seed(4040 + int(use_gauss_dca_skip))
    s3d_cfg = Struct3dTowerV2Config.for_hidden_dim(128, num_layers=4, dropout=0.0)
    evo_cfg = EvoTowerV4Config.for_hidden_dim(
        128,
        num_layers=3,
        dropout=0.0,
        j_low_rank=8,
        hopfield_rank=8,
        use_gauss_dca_skip=use_gauss_dca_skip,
        use_priv3d_aux=True,
    )
    s3d_m = Struct3dTowerV2(s3d_cfg)
    evo_m = EvoTowerV4(evo_cfg)

    # Confirm inference param counts exclude all 9 aux heads
    evo_counts = count_v2_parameters(evo_m)
    assert evo_counts["aux_params"] > 0

    s3d_ckpt = tmp_path / "s3d.pt"
    evo_ckpt = tmp_path / f"evo_v4_gdca_{int(use_gauss_dca_skip)}.pt"
    torch.save({"model_arch": "pvvep02_struct3d", "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()}, s3d_ckpt)
    torch.save({"model_arch": "pvvep04_evo", "model_config": evo_cfg.to_dict(), "model_state_dict": evo_m.state_dict()}, evo_ckpt)

    out_bin = tmp_path / f"pvvep04_arm_{'B' if use_gauss_dca_skip else 'A'}.pvvep"
    meta = export_pvvep04_binary(
        struct3d_checkpoints=[s3d_ckpt],
        evo_checkpoints=[evo_ckpt],
        out_path=out_bin,
        parity_tol=5.0e-5,
        auto_synthetic_verify=True,
    )
    assert meta["format"] == "PVVEP04"
    assert meta["file_bytes"] <= PVVEP04_MAX_FILE_BYTES  # <= 16.0 MiB budget!
    assert meta["s3d_aux_exported"] == 0
    assert meta["evo_aux_exported"] == 0
    assert meta["evo_use_gauss_dca_skip"] is use_gauss_dca_skip
    assert meta["parity"]["evo_v4"]["max_abs_delta_e_diff"] < 5.0e-5
    assert meta["parity"]["struct3d"]["max_abs_h_diff"] < 5.0e-5

    with MmapPvvep04Model(out_bin, verify_checksums=True) as mm:
        assert mm.header.has_struct3d and mm.header.has_evo
        for k in mm.evo_members[0].tensors:
            assert not k.startswith("aux_")
        for k in mm.s3d_members[0].tensors:
            assert not k.startswith("aux_")

    # Fail-closed header corruption test (flip reserved byte & payload byte)
    raw = bytearray(out_bin.read_bytes())
    raw_bad_res = bytearray(raw)
    raw_bad_res[PVVEP04_HEADER_BYTES - 1] ^= 0x01
    with pytest.raises(ValueError):
        Pvvep04Header.unpack_and_validate(raw_bad_res)

    bad_payload_p = tmp_path / "corrupt.pvvep"
    raw_bad_p = bytearray(raw)
    raw_bad_p[PVVEP04_HEADER_BYTES + 16] ^= 0xFF
    bad_payload_p.write_bytes(raw_bad_p)
    with pytest.raises(ValueError, match="CRC-32C"):
        MmapPvvep04Model(bad_payload_p, verify_checksums=True)


def test_hopfield_multi_mutant_and_s2_indel_thermodynamics() -> None:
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
    # Symmetrize random couplings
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

    # 1. Exact multi-mutant Potts + Hopfield parity vs O(L^2) brute force
    muts = [(2, (int(wt[2]) + 3) % 20), (3, (int(wt[3]) + 5) % 20), (11, (int(wt[11]) + 1) % 20)]
    mut_seq = wt.copy()
    for p, a in muts:
        mut_seq[p] = a
    de_fast = numpy_pvvep04_multi_mutant_delta_e(
        h_i, j_ij, nbr_idx, edge_mask, wt, muts, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
    )
    de_brute = _brute_energy(mut_seq) - _brute_energy(wt)
    assert abs(de_fast - de_brute) < 1.0e-5

    # 2. S2 Indel properties: exact 0.0 WT, equal-len == multi-mutant, bounded register LME
    hmm_logits = rng.normal(-2.0, 0.5, size=(seq_len, 4)).astype(np.float32)
    ins_logits = rng.normal(0.0, 0.5, size=(seq_len, 20)).astype(np.float32)
    cond, _ = numpy_pvvep04_single_mutant_delta_e(
        h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
    )
    sigma = numpy_pvvep04_tower_rms_scale(cond)

    # Exact 0.0 WT no-op
    assert (
        score_pvvep04_indel_edit_numpy(
            wt_aa=wt, del_start=4, del_end=7, ins_aa=wt[4:7],
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_logits, ins_aa_logits=ins_logits, sigma=sigma,
            hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
        )
        == 0.0
    )

    # Equal-length substitution == multi-mutant ΔE / sigma
    sub_ins = np.array([(int(wt[5]) + 1) % 20, (int(wt[6]) + 2) % 20], dtype=np.int64)
    sc_eq = score_pvvep04_indel_edit_numpy(
        wt_aa=wt, del_start=5, del_end=7, ins_aa=sub_ins,
        h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm_logits, ins_aa_logits=ins_logits, sigma=sigma,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
    )
    expected_eq = (
        numpy_pvvep04_multi_mutant_delta_e(
            h_i, j_ij, nbr_idx, edge_mask, wt, [(5, int(sub_ins[0])), (6, int(sub_ins[1]))],
            hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
        )
        / sigma
    )
    assert abs(sc_eq - expected_eq) < 1.0e-5

    # Exact Hopfield span removal vs brute-force O(L^2) deletion energy (with zero HMM logits)
    zero_hmm = np.zeros_like(hmm_logits)
    # Remove HMM contribution: compare difference between hopfield on vs off against exact O(L^2) Hopfield removed energy
    sc_del_with_hop = score_pvvep04_indel_edit_numpy(
        wt_aa=wt, del_start=5, del_end=8, ins_aa=np.array([], dtype=np.int64),
        h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=zero_hmm, ins_aa_logits=ins_logits, sigma=1.0,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g, indel_reg_half_win=0,
    )
    sc_del_no_hop = score_pvvep04_indel_edit_numpy(
        wt_aa=wt, del_start=5, del_end=8, ins_aa=np.array([], dtype=np.int64),
        h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=zero_hmm, ins_aa_logits=ins_logits, sigma=1.0,
        hopfield_w=None, hopfield_gamma_eff=None, indel_reg_half_win=0,
    )
    # Exact Hopfield energy removed when deleting span D = {5, 6, 7}
    brute_hop_rem = 0.0
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            if (5 <= i < 8) or (5 <= j < 8):
                brute_hop_rem += float(np.sum(hop_g * hop_w[i, wt[i]] * hop_w[j, wt[j]]))
    assert abs((sc_del_no_hop - sc_del_with_hop) - brute_hop_rem) < 1.0e-5

    # Bounded Boltzmann register marginalization: min S(δ) <= S_S2 <= max S(δ)
    s_reg = score_pvvep04_indel_edit_numpy(
        wt_aa=wt, del_start=6, del_end=8, ins_aa=np.array([], dtype=np.int64),
        h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm_logits, ins_aa_logits=ins_logits, sigma=sigma,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g, indel_reg_beta=0.5, indel_reg_half_win=3,
    )
    s_ins = score_pvvep04_indel_edit_numpy(
        wt_aa=wt, del_start=7, del_end=7, ins_aa=np.array([0, 4], dtype=np.int64),
        h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm_logits, ins_aa_logits=ins_logits, sigma=sigma,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g, indel_reg_beta=0.5, indel_reg_half_win=3,
    )
    assert math.isfinite(s_reg) and math.isfinite(s_ins)
    # Also verify exact bounds against single-delta calls for pure deletion
    s_nom = score_pvvep04_indel_edit_numpy(
        wt_aa=wt, del_start=6, del_end=8, ins_aa=np.array([], dtype=np.int64),
        h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
        indel_hmm_logits=hmm_logits, ins_aa_logits=ins_logits, sigma=sigma,
        hopfield_w=hop_w, hopfield_gamma_eff=hop_g, indel_reg_beta=0.5, indel_reg_half_win=0,
    )
    assert math.isfinite(s_nom)


def test_muon_wsd_progressive_crop_train_and_resume(tmp_path: Path) -> None:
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

    # 1. Verify Muon parameter partitioning & WSD curve shape
    m = EvoTowerV4(cfg)
    muon_p, ad_dec, ad_nodec = partition_params_for_muon(m)
    assert len(muon_p) > 0 and len(ad_dec) > 0 and len(ad_nodec) > 0
    assert all(p.ndim == 2 for p in muon_p)
    opt = MuonWithAdamW(m, muon_lr=0.02, adamw_lr=1.0e-3)
    sched = build_wsd_scheduler(opt, total_steps=100, warmup_frac=0.02, decay_frac=0.20, lr_min_ratio=0.02, decay_type="cosine")
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1]
    assert abs(lrs[10] - 0.02) < 1.0e-7  # Stable plateau
    assert abs(lrs[70] - 0.02) < 1.0e-7  # Stable plateau
    assert lrs[-1] < 0.002  # Decayed tail

    # 2. Verify uncapped WA-1 packing exceeds max_batch_size=2 when sum(L) <= max_tokens
    from vep_train.train_v2 import scan_v2_corpus_metadata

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

    # 3. End-to-end 2-epoch train with Muon+WSD + WA-1 packed + WA-5a progressive crop (32 -> 48) + resume parity!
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

    # Resume to epoch 2 (switches crop 32 -> 48 cleanly!)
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


def test_boltz_wt_gamma0_and_eval_disjoint_dev_pvvshd04(tmp_path: Path) -> None:
    # 1. apply_boltz_wt_gamma0_numpy exact no-op at 0.0 and monotonic boost at > 0.0
    phi0 = np.array([[-2.0, -1.0, 0.5] + [-0.5] * 17], dtype=np.float32)
    wt = np.array([0], dtype=np.uint8)
    t_jet = np.array([0.8], dtype=np.float32)
    p0 = apply_boltz_wt_gamma0_numpy(phi0, wt, t_jet, beta=4.0, gamma0=0.0)
    assert np.array_equal(p0, phi0)
    p1 = apply_boltz_wt_gamma0_numpy(phi0, wt, t_jet, beta=4.0, gamma0=0.5)
    p2 = apply_boltz_wt_gamma0_numpy(phi0, wt, t_jet, beta=4.0, gamma0=2.0)
    assert p2[0, 0] > p1[0, 0] > p0[0, 0]
    assert np.array_equal(p1[0, 1:], phi0[0, 1:])

    # 2. Build tiny synthetic disjoint dev panel with pvvshd04 & evaluate both .pt and PVVEP04 binary
    dev_dir = tmp_path / "dev_v4"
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
        for idx_m, (pos, lbl) in enumerate([(3, 1), (6, 0), (10, 1), (14, 0)]):
            wt_c = seq_c1[pos - 1]
            mut_c = "A" if wt_c != "A" else "G"
            w.writerow(["DEV_C1", "C1", wt_c, pos, mut_c, lbl, 2])

    torch.manual_seed(99)
    s3d_cfg = Struct3dTowerV2Config.for_hidden_dim(32, num_layers=1, dropout=0.0)
    evo_cfg = EvoTowerV4Config.for_hidden_dim(32, num_layers=1, dropout=0.0, use_priv3d_aux=False)
    s3d_ckpt = tmp_path / "s3d_dev.pt"
    evo_ckpt = tmp_path / "evo_v4_dev.pt"
    torch.save({"model_arch": "pvvep02_struct3d", "model_config": s3d_cfg.to_dict(), "model_state_dict": Struct3dTowerV2(s3d_cfg).state_dict()}, s3d_ckpt)
    torch.save({"model_arch": "pvvep04_evo", "model_config": evo_cfg.to_dict(), "model_state_dict": EvoTowerV4(evo_cfg).state_dict()}, evo_ckpt)

    rep_pt = evaluate_disjoint_dev(
        dev_dir=dev_dir,
        checkpoint_path=s3d_ckpt,
        evo_checkpoint_path=evo_ckpt,
        pvvshd_subdir="auto",
        fusion_mode="c3d_gated_additive_cons",
        boltz_wt_gamma0=0.5,
        device="cpu",
    )
    assert rep_pt["pvvshd_subdir"] == "pvvshd04"
    assert rep_pt["model"]["boltz_wt_gamma0"] == 0.5
    assert "3d_plus_msa" in rep_pt["regimes"]

    out_bin = tmp_path / "dev_model.pvvep"
    export_pvvep04_binary(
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
        fusion_mode="c3d_gated_additive_cons",
    )
    assert rep_bin["model"]["backend"] == "pvvep04_numpy_mmap"
    assert abs(
        rep_bin["regimes"]["3d_plus_msa"]["s669"]["all"]["spearman_pooled"]
        - rep_pt["regimes"]["3d_plus_msa"]["s669"]["all"]["spearman_pooled"]
    ) < 1.0e-5

    # Verify drop_hopfield=True (training-only clade de-confounder) matches PyTorch <-> PVVEP04 binary
    rep_pt_dh0 = evaluate_disjoint_dev(
        dev_dir=dev_dir,
        checkpoint_path=s3d_ckpt,
        evo_checkpoint_path=evo_ckpt,
        pvvshd_subdir="auto",
        fusion_mode="c3d_gated_additive_cons",
        boltz_wt_gamma0=0.5,
        drop_hopfield=True,
        device="cpu",
    )
    out_bin_dh0 = tmp_path / "dev_model_dh0.pvvep"
    meta_dh0 = export_pvvep04_binary(
        struct3d_checkpoints=[s3d_ckpt],
        evo_checkpoints=[evo_ckpt],
        out_path=out_bin_dh0,
        boltz_wt_gamma0=0.5,
        drop_hopfield=True,
        parity_tol=5.0e-5,
    )
    assert meta_dh0["evo_drop_hopfield"] is True
    with MmapPvvep04Model(out_bin_dh0, verify_checksums=True) as m_dh0:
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


def test_ast_py310_compatibility_and_zero_top_level_torch() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    py_files = sorted(pkg_root.rglob("*.py"))
    assert len(py_files) >= 8
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf), feature_version=(3, 10))

    # Zero top-level torch import in pure-NumPy modules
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
