# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-contained synthetic `PVVSHD04` + Option-A `fold_override_v3.json` writer for unit tests."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from ..calibration.option_a_bins import option_a_cell_labels
from ..constants import (
    GAUSS_DCA_J_PAIR_DTYPE,
    NO_OFFSET,
    NUM_CLOSURE_3D_CHANNELS,
    NUM_COFACTOR_GEOM_CHANNELS,
    NUM_GNM_DYNAMICS_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    NUM_TKF91_INDEL_CHANNELS,
    PVVSHD_V4_HEADER_BYTES,
    PVVSHD_V4_MAGIC,
    PVVSHD_V4_NUM_SECTIONS,
    PVVSHD_V4_RECORD_BYTES,
    PVVSHD_V4_VERSION,
    RAW_VEP_RECORD_V4_DTYPE,
    AuxPresenceFlags,
    ResidueAuxBits,
    StructureModality,
    VepCorpusStratum,
)
from ..data.fold_override import FOLD_OVERRIDE_SCHEMA_VERSION, compute_seq_hash64_sha256
from ..data.gemme34_sidecar import (
    LW7_CLASS_LUT,
    PVG34S01_HEADER_STRUCT,
    PVG34S01_MAGIC,
    PVG34S01_VERSION,
    sidecar_path_for_shard,
)
from ..data.shards import PvvshdCorpus, PvvshdShard
from ..math_utils import crc32c


def _align64(n: int) -> int:
    return (n + 63) & ~63


def write_synthetic_pvvshd04_corpus(
    out_dir: Path,
    *,
    specs: list[tuple[str, int, int, float]] | None = None,
    strata: list[VepCorpusStratum] | None = None,
    homolog_counts: list[int] | None = None,
    seed: int = 20260404,
    corrupt_gemme_ind: bool = False,
) -> Path:
    """Writes a strictly valid 64B-aligned 44-section `PVVSHD04` shard + `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    if specs is None:
        specs = [
            ("P00001", 22, 0, 512.0),
            ("P00002", 30, 0, 256.0),
            ("P00003", 26, 0, 128.0),
            ("P00004", 24, 1, 320.0),
            ("P00005", 28, 1, 96.0),
            ("P00006", 20, 1, 180.0),
        ]

    n_rec = len(specs)
    records = np.zeros((n_rec,), dtype=RAW_VEP_RECORD_V4_DTYPE)
    acc_offsets: list[int] = [0]
    acc_bytes = bytearray()

    aa_l: list[Any] = []
    sf_l: list[Any] = []
    ac_l: list[Any] = []
    coords_l: list[Any] = []
    cm_l: list[Any] = []
    cq_l: list[Any] = []
    dssp_l: list[Any] = []
    hse_l: list[Any] = []
    pv_l: list[Any] = []
    daa_l: list[Any] = []
    kr_l: list[Any] = []
    sh_l: list[Any] = []
    ts_l: list[Any] = []
    hom_l: list[Any] = []
    apc_rows: list[int] = []
    apc_dsts: list[int] = []
    apc_vals: list[float] = []
    cj_l: list[Any] = []
    cd_l: list[Any] = []
    ih_t_l: list[Any] = []
    ih_v_l: list[Any] = []
    ins_l: list[Any] = []
    cof_m_l: list[Any] = []
    cof_g_l: list[Any] = []
    clos_l: list[Any] = []
    iss_l: list[Any] = []
    gepi_l: list[Any] = []
    gind_l: list[Any] = []
    b4_l: list[Any] = []
    b16_l: list[Any] = []
    tkf_l: list[Any] = []
    gdca_rows: list[int] = []
    gdca_dsts: list[int] = []
    gdca_vals: list[float] = []
    gdca_jp_l: list[Any] = []
    gnm_l: list[Any] = []
    pddg_l: list[Any] = []

    res_cur = msa_cur = sh_cur = ts_cur = evo_cur = hom_cur = gdca_j_cur = 0
    for idx, (acc, seq_len, fold_id, neff_full) in enumerate(specs):
        acc_bytes.extend(acc.encode("ascii"))
        acc_offsets.append(len(acc_bytes))
        rec = records[idx]
        rec["seq_len"] = seq_len
        rec["num_conformers"] = 1
        rec_hom_cnt = 12 if homolog_counts is None else int(homolog_counts[idx])
        rec["homolog_count"] = rec_hom_cnt
        rec["num_distinct_tiers"] = 1
        rec["stratum"] = int(VepCorpusStratum.AFDB_SWISSPROT if strata is None else strata[idx])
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
            | AuxPresenceFlags.CONFORMER_RMSF
            | AuxPresenceFlags.NORM_BFACTOR
        )
        rec["u30_cid"] = 1000 + idx
        rec["sprot_cid"] = 2000 + idx
        rec["seq_hash64"] = 9000 + idx
        rec["res_offset"] = res_cur
        rec["coord_offset"] = res_cur
        rec["sec_conf_offset"] = NO_OFFSET
        rec["msa_res_offset"] = msa_cur
        rec["shell_block_offset"] = sh_cur
        rec["tier_scalar_offset"] = ts_cur
        rec["homolog_offset"] = hom_cur
        rec["apc_row_offset"] = len(apc_rows)
        rec["pvtopo_offset"] = res_cur
        rec["partner_offset"] = NO_OFFSET
        rec["partner_count"] = 0
        rec["evo_tier_res_offset"] = evo_cur
        rec["gauss_dca_row_offset"] = len(gdca_rows)
        rec["gauss_dca_j_offset"] = gdca_j_cur
        rec["tier_dedup_map"] = np.array([0, 0, 0], dtype=np.uint8)
        rec["n_eff_tier_f16"] = np.array([neff_full, neff_full, neff_full], dtype=np.float16)
        rec["shell_present_mask"] = np.uint16(0b11111)
        sh_neffs = np.array([1.2, 2.0, 3.0, 4.0, math.log1p(neff_full)], dtype=np.float16)
        rec["shell_log1p_neff_v4_f16"][:5] = sh_neffs
        rec["shell_log1p_neff_f16"][:3] = sh_neffs[:3]

        aa_l.append(rng.integers(0, 20, size=seq_len, dtype=np.uint8))
        sf_l.append(np.full(seq_len, int(ResidueAuxBits.HAS_MSA_COL | ResidueAuxBits.RMSF_VALID | ResidueAuxBits.BFACTOR_VALID), dtype=np.uint16))
        ac_l.append(rng.normal(0.0, 0.3, size=(seq_len, 4)).astype(np.float16))
        t = np.arange(seq_len, dtype=np.float32)
        ca = np.stack([2.3 * np.cos(t * 1.7), 2.3 * np.sin(t * 1.7), 1.5 * t], axis=-1)
        off_n = np.array([-1.2, 0.2, -0.3], dtype=np.float32)
        off_c = np.array([1.2, -0.1, 0.3], dtype=np.float32)
        off_o = np.array([1.5, 0.9, 0.5], dtype=np.float32)
        coords_l.append(np.stack([ca + off_n, ca, ca + off_c, ca + off_o], axis=1).astype(np.float32))
        cm_l.append(np.ones(seq_len, dtype=np.uint8))
        cq_l.append(np.full(seq_len, 90.0, dtype=np.float16))
        dssp_l.append(np.full(seq_len, 1 | (2 << 2), dtype=np.uint8))
        hse_l.append(np.full((seq_len, 2), 0.5, dtype=np.float16))
        pv = np.zeros((seq_len, 13), dtype=np.float16)
        pv[:, 0] = np.float16(1.0)
        pv_l.append(pv)
        daa_l.append(rng.dirichlet(np.ones(20), size=seq_len).astype(np.float16))
        kr_l.append(rng.normal(0.0, 0.5, size=(seq_len, 2)).astype(np.float16))

        for _ in range(NUM_PHYLO_SHELLS_V4):
            probs = rng.dirichlet(np.ones(20), size=seq_len)
            q = np.floor(probs * 255.0).astype(np.int64)
            q[np.arange(seq_len), np.argmax(probs, axis=1)] += 255 - q.sum(axis=1)
            sh_l.append(q.astype(np.uint8))
        sh_cur += NUM_PHYLO_SHELLS_V4 * seq_len

        ts = np.zeros((seq_len, 4), dtype=np.float16)
        ts[:, 0], ts[:, 1], ts[:, 2], ts[:, 3] = 0.7, 0.4, 0.05, 0.9
        ts_l.append(ts)
        ts_cur += seq_len
        hom_l.append(rng.integers(0, 20, size=(12, seq_len), dtype=np.uint8).reshape(-1))
        hom_cur += 12 * seq_len

        apc_rows.append(len(apc_dsts))
        gdca_rows.append(len(gdca_dsts))
        jpairs: list[Any] = []
        for i in range(seq_len):
            for j in (i - 3, i + 3, i - 8, i + 8):
                if 0 <= j < seq_len:
                    apc_dsts.append(j)
                    apc_vals.append(0.35)
                    gdca_dsts.append(j)
                    gdca_vals.append(0.65)
            apc_rows.append(len(apc_dsts))
            gdca_rows.append(len(gdca_dsts))
            for delta in (3, 8):
                if i + delta < seq_len:
                    jb = rng.normal(0.0, 0.3, size=(20, 20)).astype(np.float32)
                    jb -= jb.mean(axis=-1, keepdims=True)
                    jb -= jb.mean(axis=-2, keepdims=True)
                    m_abs = float(np.max(np.abs(jb)))
                    jp = np.zeros((), dtype=GAUSS_DCA_J_PAIR_DTYPE)
                    jp["src"], jp["dst"], jp["scale_f16"], jp["pad"] = np.uint16(i), np.uint16(i + delta), np.float16(m_abs), np.uint16(0)
                    jp["j_i8"] = np.clip(np.round(jb / max(m_abs, 1e-6) * 127.0), -127, 127).astype(np.int8).reshape(-1)
                    jpairs.append(jp)
        if jpairs:
            rec["gauss_dca_j_count"] = len(jpairs)
            gdca_jp_l.append(np.stack(jpairs, axis=0))
            gdca_j_cur += len(jpairs)
        else:
            rec["gauss_dca_j_offset"] = NO_OFFSET

        cj_l.append(rng.integers(1, 200, size=(seq_len, 20), dtype=np.uint8))
        cd_l.append(rng.integers(1, 200, size=(seq_len, 20), dtype=np.uint8))
        ih_t_l.append(np.full((seq_len, NUM_INDEL_HMM_CHANNELS), 0.1, dtype=np.float16))
        ih_v_l.append(np.full(seq_len, 0x0F, dtype=np.uint8))
        ins_q = np.zeros((seq_len, 20), dtype=np.uint8)
        ins_q[:, 0] = 255
        ins_l.append(ins_q)
        cof_m_l.append(np.zeros(seq_len, dtype=np.uint16))
        cof_g_l.append(np.zeros((seq_len, NUM_COFACTOR_GEOM_CHANNELS), dtype=np.float16))
        clos_l.append(np.zeros((seq_len, NUM_CLOSURE_3D_CHANNELS), dtype=np.float16))
        iss_l.append(np.zeros(seq_len, dtype=np.uint8))
        gepi_l.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        if corrupt_gemme_ind:
            gind_l.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        else:
            cls_vals = rng.normal(0.0, 1.0, size=(seq_len, 7)).astype(np.float32)
            gind_pure = cls_vals[:, np.asarray(LW7_CLASS_LUT, dtype=np.int64)].astype(np.float16)
            gind_l.append(gind_pure)
        b4_l.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        b16_l.append(rng.normal(0.0, 1.0, size=(seq_len, 20)).astype(np.float16))
        tkf_l.append(rng.uniform(0.0, 1.0, size=(seq_len, NUM_TKF91_INDEL_CHANNELS)).astype(np.float16))
        gnm_l.append(rng.normal(0.0, 1.0, size=(seq_len, NUM_GNM_DYNAMICS_CHANNELS)).astype(np.float16))
        pddg_l.append(rng.normal(0.0, 1.5, size=(seq_len, 20)).astype(np.float16))
        res_cur += seq_len
        msa_cur += seq_len
        evo_cur += seq_len

    secs: list[tuple[bytes, int]] = [
        (records.tobytes(), PVVSHD_V4_RECORD_BYTES),
        (np.asarray(acc_offsets, dtype="<u4").tobytes(), 4),
        (bytes(acc_bytes), 1),
        (np.concatenate(aa_l).astype(np.uint8).tobytes(), 1),
        (np.concatenate(sf_l).astype("<u2").tobytes(), 2),
        (np.concatenate(ac_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(coords_l, axis=0).astype("<f4").tobytes(), 4),
        (np.concatenate(cm_l).astype(np.uint8).tobytes(), 1),
        (np.concatenate(cq_l).astype("<f2").tobytes(), 2),
        (b"", 4),
        (b"", 1),
        (np.concatenate(sh_l, axis=0).astype(np.uint8).tobytes(), 1),
        (np.concatenate(ts_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(daa_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(kr_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(hom_l).astype(np.uint8).tobytes(), 1),
        (np.asarray(apc_rows, dtype="<u4").tobytes(), 4),
        (np.asarray(apc_dsts, dtype="<u2").tobytes(), 2),
        (np.asarray(apc_vals, dtype="<f2").tobytes(), 2),
        (np.concatenate(pv_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(dssp_l).astype(np.uint8).tobytes(), 1),
        (np.concatenate(hse_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(cj_l, axis=0).astype(np.uint8).tobytes(), 1),
        (np.concatenate(cd_l, axis=0).astype(np.uint8).tobytes(), 1),
        (np.concatenate(ih_t_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(ih_v_l).astype(np.uint8).tobytes(), 1),
        (np.concatenate(ins_l, axis=0).astype(np.uint8).tobytes(), 1),
        (b"", 4),
        (b"", 4),
        (np.concatenate(cof_m_l).astype("<u2").tobytes(), 2),
        (np.concatenate(cof_g_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(clos_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(iss_l).astype(np.uint8).tobytes(), 1),
        (np.concatenate(gepi_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(gind_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(b4_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(b16_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(tkf_l, axis=0).astype("<f2").tobytes(), 2),
        (np.asarray(gdca_rows, dtype="<u4").tobytes(), 4),
        (np.asarray(gdca_dsts, dtype="<u2").tobytes(), 2),
        (np.asarray(gdca_vals, dtype="<f2").tobytes(), 2),
        (np.concatenate(gdca_jp_l, axis=0).tobytes() if gdca_jp_l else b"", 408),
        (np.concatenate(gnm_l, axis=0).astype("<f2").tobytes(), 2),
        (np.concatenate(pddg_l, axis=0).astype("<f2").tobytes(), 2),
    ]
    assert len(secs) == PVVSHD_V4_NUM_SECTIONS
    payload = bytearray()
    descs = bytearray()
    for raw_b, esz in secs:
        off = PVVSHD_V4_HEADER_BYTES + len(payload)
        blen = len(raw_b)
        descs.extend(struct.pack("<QQII", off, blen, crc32c(raw_b), esz))
        payload.extend(raw_b)
        pad = _align64(blen) - blen
        if pad:
            payload.extend(b"\x00" * pad)

    p_sha = hashlib.sha256(payload).digest()
    hdr_pre = struct.pack(
        "<8sIIIIIIQQQQ32s28sI",
        PVVSHD_V4_MAGIC, PVVSHD_V4_VERSION, 0, n_rec, PVVSHD_V4_NUM_SECTIONS, 0, PVVSHD_V4_RECORD_BYTES,
        res_cur, res_cur, msa_cur, hom_cur, p_sha, b"\x00" * 28, 0,
    )
    hdr_wo_crc = hdr_pre[:-4] + struct.pack("<I", 0) + bytes(descs)
    hdr_pad = hdr_wo_crc + b"\x00" * (PVVSHD_V4_HEADER_BYTES - len(hdr_wo_crc))
    hdr_crc = crc32c(hdr_pad)
    hdr = hdr_pre[:-4] + struct.pack("<I", hdr_crc) + bytes(descs) + b"\x00" * (PVVSHD_V4_HEADER_BYTES - len(hdr_wo_crc))
    assert len(hdr) == PVVSHD_V4_HEADER_BYTES

    shard_name = "shard_0000.pvvshd"
    (out_dir / shard_name).write_bytes(hdr + bytes(payload))
    manifest = {
        "format_version": PVVSHD_V4_VERSION,
        "num_shards": 1,
        "total_records": n_rec,
        "shards": [{"shard_index": 0, "filename": shard_name, "num_records": n_rec}],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


def write_synthetic_option_a_override(shd_dir: Path, out_json: Path, *, skew_weights: bool = True) -> Path:
    manifest_bytes = (shd_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    m_sha = hashlib.sha256(manifest_bytes).hexdigest()
    cells = [
        {
            "cell_index": c,
            "stratum": option_a_cell_labels(c)[0],
            "neff_bin": option_a_cell_labels(c)[1],
            "seq_len_bin": option_a_cell_labels(c)[2],
            "corpus_count": 10,
            "isolated_pool_count": 10,
            "train_count": 5,
            "val_count": 5,
            "target_val_count": 5.0,
            "importance_weight": (0.5 + 0.05 * c) if skew_weights else 1.0,
        }
        for c in range(48)
    ]
    shards_out = []
    tot = 0
    with PvvshdCorpus(shd_dir) as corp:
        for s_i, sh in enumerate(corp.shards):
            n = len(sh)
            tot += n
            fids = [int(sh.records["fold_id"][i]) for i in range(n)]
            shards_out.append({
                "shard_index": s_i,
                "filename": manifest["shards"][s_i]["filename"],
                "num_records": n,
                "seq_hash64_sha256": compute_seq_hash64_sha256(sh.records["seq_hash64"]),
                "fold_ids": fids,
            })
    payload = {
        "schema_version": FOLD_OVERRIDE_SCHEMA_VERSION,
        "num_folds": 2,
        "allowed_val_folds": [1],
        "total_records": tot,
        "num_shards": len(shards_out),
        "source_manifest_sha256": m_sha,
        "option_a_summary": {"cells": cells},
        "shards": shards_out,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_json


def write_pvg34s01_sidecar(
    shard_path: Path,
    sidecar_dir: Path,
    *,
    data: np.ndarray | None = None,
    seed: int = 9991,
    corrupt_payload_crc: bool = False,
    corrupt_sec35_crc: bool = False,
    bad_magic: bool = False,
    bad_version: bool = False,
    nonzero_reserved: bool = False,
    bad_num_records: bool = False,
    bad_num_tier_res: bool = False,
    pad_64b: bool = False,
) -> Path:
    """Writes a `PVG34S01` companion `#34` sidecar matching `shard_path` (with optional corruption flags)."""
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    with PvvshdShard(shard_path) as sh:
        n_recs = len(sh)
        assert sh.evo_gemme_ind_f16 is not None
        n_rows = int(sh.evo_gemme_ind_f16.shape[0])
        sec35_crc = int(sh.sections[35][2])
    if data is None:
        rng = np.random.Generator(np.random.PCG64(seed))
        cls_vals = rng.normal(0.0, 1.0, size=(n_rows, 7)).astype(np.float32)
        arr = cls_vals[:, np.asarray(LW7_CLASS_LUT, dtype=np.int64)].astype("<f2")
    else:
        arr = np.asarray(data, dtype="<f2").reshape(n_rows, 20)
    raw_payload = arr.tobytes()
    p_crc = crc32c(raw_payload) ^ (1 if corrupt_payload_crc else 0)
    hdr = PVG34S01_HEADER_STRUCT.pack(
        b"BADMAGIC" if bad_magic else PVG34S01_MAGIC,
        99 if bad_version else PVG34S01_VERSION,
        n_recs + (1 if bad_num_records else 0),
        n_rows + (1 if bad_num_tier_res else 0),
        p_crc,
        sec35_crc ^ (1 if corrupt_sec35_crc else 0),
        (b"\x01" + b"\x00" * 31) if nonzero_reserved else (b"\x00" * 32),
    )
    out_bytes = bytearray(hdr + raw_payload)
    if pad_64b:
        rem = len(out_bytes) % 64
        if rem:
            out_bytes.extend(b"\x00" * (64 - rem))
    out_p = sidecar_path_for_shard(sidecar_dir, shard_path)
    out_p.write_bytes(bytes(out_bytes))
    return out_p
