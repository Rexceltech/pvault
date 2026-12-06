# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & cross-language wire-parity tests for PVVSHD02 zero-copy reader and verifier (stdlib + numpy only)."""

from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
from typing import Any, Callable
import unittest
from contextlib import redirect_stdout

import numpy as np

from vep_train.constants import (
    AuxPresenceFlags,
    BACKBONE_COORD_FLOATS,
    CofactorPocketBits,
    HEADER_PREFIX_STRUCT,
    INDEL_SS_CA_BRIDGE_VALID_BIT,
    MAX_PARTNER_RESIDUES,
    MsaDepthTier,
    NO_OFFSET,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_CLOSURE_3D_CHANNELS,
    NUM_COFACTOR_GEOM_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    PVVSHD_HEADER_BYTES,
    PVVSHD_MAGIC,
    PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES,
    PVVSHD_V2_MAGIC,
    PVVSHD_V2_NUM_SECTIONS,
    PVVSHD_V2_RECORD_BYTES,
    PVVSHD_V2_VERSION,
    PVVSHD_VERSION,
    RAW_VEP_RECORD_DTYPE,
    RAW_VEP_RECORD_V2_DTYPE,
    ResidueAuxBits,
    SECTION_DESC_STRUCT,
    SECTION_NAMES,
    SECTION_NAMES_V2,
    StructureModality,
    VepCorpusStratum,
    crc32c,
)
from vep_train.dataset import PvvshdCorpus, PvvshdShard, PvvshdTorchDataset
from vep_train.tests.test_dataset import _write_synthetic_shard as _write_synthetic_v1_shard
from vep_train.verify_shards import main as verify_main, verify_pvvshd_corpus


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _build_synthetic_v2_data(
    fold_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Builds a valid multi-record PVVSHD02 shard data dictionary (mutable for targeted failure tests)."""
    if fold_ids is None:
        fold_ids = [0, 1, 2]
    n_rec = len(fold_ids)
    seq_len = 36
    records = np.zeros(n_rec, dtype=RAW_VEP_RECORD_V2_DTYPE)
    acc_offsets = [0]
    acc_bytes = bytearray()

    aa_list: list[np.ndarray] = []
    aux_flags_list: list[np.ndarray] = []
    aux_cont_list: list[np.ndarray] = []
    coord_list: list[np.ndarray] = []
    cmask_list: list[np.ndarray] = []
    cqual_list: list[np.ndarray] = []
    shells_list: list[np.ndarray] = []
    scalars_list: list[np.ndarray] = []
    deep_aa_list: list[np.ndarray] = []
    krate_list: list[np.ndarray] = []
    homolog_list: list[np.ndarray] = []
    apc_rows_list: list[np.ndarray] = []
    apc_dst_list: list[np.uint16] = []
    apc_val_list: list[np.float16] = []
    pvtopo_list: list[np.ndarray] = []
    dssp_3di_list: list[np.ndarray] = []
    hse_ud_list: list[np.ndarray] = []

    # PVVSHD02 sections #22..#32
    evo_jump_list: list[np.ndarray] = []
    evo_depth_list: list[np.ndarray] = []
    indel_trans_list: list[np.ndarray] = []
    indel_valid_list: list[np.ndarray] = []
    indel_ins_aa_list: list[np.ndarray] = []
    partner_coord_list: list[np.ndarray] = []
    partner_meta_list: list[np.ndarray] = []
    cofactor_mask_list: list[np.ndarray] = []
    cofactor_geom_list: list[np.ndarray] = []
    closure_3d_list: list[np.ndarray] = []
    indel_ss_list: list[np.ndarray] = []

    coord_cursor = 0
    msa_cursor = 0
    shell_cursor = 0
    tier_scalar_cursor = 0
    homolog_cursor = 0
    apc_row_cursor = 0
    pvtopo_cursor = 0
    evo_tier_cursor = 0
    partner_cursor = 0

    for i, fold in enumerate(fold_ids):
        has_3d = (i != 1)  # record 1 is MSA-only when n_rec >= 2
        has_msa = (i != 2)  # record 2 is 3D-only when n_rec >= 3
        has_partner = (i == 0)

        acc = f"V2SYNTH_{i:03d}"
        acc_bytes.extend(acc.encode("utf-8"))
        acc_offsets.append(len(acc_bytes))

        rec = records[i]
        rec["res_offset"] = i * seq_len
        rec["sec_conf_offset"] = NO_OFFSET
        rec["seq_hash64"] = 2000 + i
        rec["u30_cid"] = 100 + i
        rec["sprot_cid"] = 500 + i
        rec["pfam_fam_id"] = 700 + i
        rec["pfam_clan_id"] = 900 + i
        rec["seq_len"] = seq_len
        rec["fold_id"] = fold

        flags = AuxPresenceFlags.NONE
        aa_list.append(np.arange(seq_len, dtype=np.uint8) % 20)
        aux_site = np.zeros(seq_len, dtype="<u2")
        if has_msa:
            aux_site[:] = int(ResidueAuxBits.HAS_MSA_COL)
        aux_flags_list.append(aux_site)
        aux_cont_list.append(np.full((seq_len, 4), 0.1, dtype="<f2"))

        if has_3d:
            rec["coord_offset"] = coord_cursor
            rec["stratum"] = int(VepCorpusStratum.PDB100)
            rec["modality"] = int(StructureModality.EXPERIMENTAL)
            rec["num_conformers"] = 1
            flags |= AuxPresenceFlags.HAS_3D_COORDS | AuxPresenceFlags.HAS_3D_GEOM_TRACKS
            coord_list.append(np.ones((seq_len, BACKBONE_COORD_FLOATS), dtype="<f4") * (1.0 + i))
            cmask = np.ones(seq_len, dtype=np.uint8)
            cmask[0] = 0  # unmodeled N-terminal residue to test zero-sentinel enforcement
            cmask_list.append(cmask)
            cqual_list.append(np.zeros(seq_len, dtype="<f2"))
            dssp_3di_list.append(np.full(seq_len, (1 | (7 << 2)), dtype=np.uint8))
            hse_ud_list.append(np.full((seq_len, 2), 0.375, dtype="<f2"))

            cof_mask = np.zeros(seq_len, dtype="<u2")
            cof_geom = np.zeros((seq_len, NUM_COFACTOR_GEOM_CHANNELS), dtype="<f2")
            cof_mask[4] = int(
                CofactorPocketBits.PROSTHETIC_METAL_OR_REDOX | CofactorPocketBits.HAS_BACKBONE_DONOR
            )
            cof_geom[4, 0] = np.float16(0.40)
            cof_geom[4, 1] = np.float16(0.50)
            flags |= AuxPresenceFlags.HAS_COFACTOR_3D
            cofactor_mask_list.append(cof_mask)
            cofactor_geom_list.append(cof_geom)

            closure = np.zeros((seq_len, NUM_CLOSURE_3D_CHANNELS), dtype="<f2")
            indel_ss = np.zeros(seq_len, dtype=np.uint8)
            # Site 1: modeled, invalid bridge (`ca_bridge_valid == 0`), ch 0..1 must be 0.0
            indel_ss[1] = 2
            closure[1, 2] = np.float16(0.60)
            closure[1, 3] = np.float16(0.50)
            closure[1, 4] = np.float16(0.0)
            # Sites 2..seq_len-1: modeled with valid C-alpha bridge (`bit 7` set)
            for c in range(2, seq_len):
                indel_ss[c] = 4 | INDEL_SS_CA_BRIDGE_VALID_BIT
                closure[c, 0] = np.float16(0.55)
                closure[c, 1] = np.float16(0.28)
                closure[c, 2] = np.float16(0.75)
                closure[c, 3] = np.float16(0.50)
                closure[c, 4] = np.float16(1.00)
            closure_3d_list.append(closure)
            indel_ss_list.append(indel_ss)
            coord_cursor += seq_len
        else:
            rec["coord_offset"] = NO_OFFSET
            rec["stratum"] = int(VepCorpusStratum.MSA_ONLY)
            rec["modality"] = int(StructureModality.NONE)
            rec["num_conformers"] = 0

        if has_partner:
            p_cnt = 4
            rec["partner_offset"] = partner_cursor
            rec["partner_count"] = p_cnt
            flags |= AuxPresenceFlags.HAS_PARTNER_3D
            p_coords = np.arange(p_cnt * BACKBONE_COORD_FLOATS, dtype="<f4").reshape(p_cnt, 4, 3) * 0.25
            p_meta = np.array(
                [
                    1 | (10 << 16),
                    1 | (11 << 16),
                    2 | (5 << 16),
                    2 | (6 << 16),
                ],
                dtype="<u4",
            )
            partner_coord_list.append(p_coords.reshape(p_cnt, BACKBONE_COORD_FLOATS))
            partner_meta_list.append(p_meta)
            partner_cursor += p_cnt
        else:
            rec["partner_offset"] = NO_OFFSET
            rec["partner_count"] = 0

        if has_msa:
            dt = 2 if i == 0 else 1
            rec["msa_res_offset"] = msa_cursor
            rec["shell_block_offset"] = shell_cursor
            rec["tier_scalar_offset"] = tier_scalar_cursor
            rec["homolog_offset"] = homolog_cursor
            rec["apc_row_offset"] = apc_row_cursor
            rec["pvtopo_offset"] = pvtopo_cursor
            rec["evo_tier_res_offset"] = evo_tier_cursor
            rec["num_distinct_tiers"] = dt
            rec["tier_dedup_map"] = np.array([0, 1, 1] if dt == 2 else [0, 0, 0], dtype=np.uint8)
            rec["shell_present_mask"] = 0b001001 if dt == 2 else 0b000001
            rec["homolog_count"] = 1
            flags |= (
                AuxPresenceFlags.HAS_MSA
                | AuxPresenceFlags.HAS_HOMOLOGS
                | AuxPresenceFlags.PVTOPO_V2
                | AuxPresenceFlags.HAS_CLADE_JUMP
                | AuxPresenceFlags.HAS_INDEL_HMM
            )

            pop_shells = int(rec["shell_present_mask"]).bit_count()
            shell_blk = np.zeros((pop_shells * seq_len, NUM_AA_CHANNELS), dtype=np.uint8)
            shell_blk[:, 0] = 255
            shells_list.append(shell_blk)
            scalars_list.append(np.full((dt * seq_len, 4), 0.5, dtype="<f2"))
            deep_aa_list.append(np.full((seq_len, NUM_AA_CHANNELS), 0.05, dtype="<f2"))
            krate_list.append(np.full((seq_len, 2), 0.5, dtype="<f2"))
            homolog_list.append(np.ones(seq_len, dtype=np.uint8))

            for t_idx in range(dt):
                ebase = len(apc_dst_list)
                row_offs = np.full(seq_len + 1, ebase, dtype="<u4")
                row_offs[3:] = ebase + 1
                apc_rows_list.append(row_offs)
                apc_dst_list.append(np.uint16(15 + t_idx))
                apc_val_list.append(np.float16(0.35 + 0.05 * t_idx))
            pvtopo_list.append(np.full((seq_len, 13), 1.0 / 13.0, dtype="<f2"))

            jump = np.zeros((dt * seq_len, NUM_AA_CHANNELS), dtype=np.uint8)
            depth = np.zeros((dt * seq_len, NUM_AA_CHANNELS), dtype=np.uint8)
            for t_idx in range(dt):
                sl = slice(t_idx * seq_len, (t_idx + 1) * seq_len)
                jump[sl, 1] = 180 + 20 * t_idx
                depth[sl, 1] = 110 + 15 * t_idx
            evo_jump_list.append(jump)
            evo_depth_list.append(depth)

            indel_trans = np.zeros((seq_len, NUM_INDEL_HMM_CHANNELS), dtype="<f2")
            indel_valid = np.zeros(seq_len, dtype=np.uint8)
            indel_ins_aa = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.uint8)
            for c in range(1, seq_len - 1):
                indel_valid[c] = 0b1101  # ch 0, 2, 3 valid; ch 1 masked (must be 0.0)
                indel_trans[c, 0] = np.float16(0.10)
                indel_trans[c, 2] = np.float16(0.05)
                indel_trans[c, 3] = np.float16(0.50)
                indel_ins_aa[c, 0] = 255
            indel_trans_list.append(indel_trans)
            indel_valid_list.append(indel_valid)
            indel_ins_aa_list.append(indel_ins_aa)

            msa_cursor += seq_len
            shell_cursor += pop_shells * seq_len
            tier_scalar_cursor += dt * seq_len
            homolog_cursor += seq_len
            apc_row_cursor += dt * (seq_len + 1)
            pvtopo_cursor += seq_len
            evo_tier_cursor += dt * seq_len
        else:
            rec["msa_res_offset"] = NO_OFFSET
            rec["shell_block_offset"] = NO_OFFSET
            rec["tier_scalar_offset"] = NO_OFFSET
            rec["homolog_offset"] = NO_OFFSET
            rec["apc_row_offset"] = NO_OFFSET
            rec["pvtopo_offset"] = NO_OFFSET
            rec["evo_tier_res_offset"] = NO_OFFSET
            rec["num_distinct_tiers"] = 0
            rec["tier_dedup_map"] = np.full(3, NO_TIER_SLOT, dtype=np.uint8)
            rec["shell_present_mask"] = 0
            rec["homolog_count"] = 0

        rec["aux_flags"] = int(flags)

    def _cat(arrs: list[np.ndarray], dtype: Any, cols: int | None = None) -> np.ndarray:
        if arrs:
            return np.concatenate(arrs, axis=0)
        shape = (0, cols) if cols is not None else (0,)
        return np.zeros(shape, dtype=dtype)

    return {
        "records": records,
        "accession_offsets": np.array(acc_offsets, dtype="<u4"),
        "accession_bytes": np.frombuffer(bytes(acc_bytes), dtype=np.uint8).copy(),
        "aa_u8": _cat(aa_list, np.uint8),
        "aux_site_flags_u16": _cat(aux_flags_list, "<u2"),
        "aux_cont_f16": _cat(aux_cont_list, "<f2", 4),
        "coord_n_ca_c_o_f32": _cat(coord_list, "<f4", BACKBONE_COORD_FLOATS),
        "coord_mask_u8": _cat(cmask_list, np.uint8),
        "coord_qual_f16": _cat(cqual_list, "<f2"),
        "sec_conf_n_ca_c_o_f32": np.zeros((0, BACKBONE_COORD_FLOATS), dtype="<f4"),
        "sec_conf_mask_u8": np.zeros((0,), dtype=np.uint8),
        "phylo_shells_u8": _cat(shells_list, np.uint8, NUM_AA_CHANNELS),
        "phylo_tier_scalars_f16": _cat(scalars_list, "<f2", 4),
        "deep_aa_target_f16": _cat(deep_aa_list, "<f2", NUM_AA_CHANNELS),
        "phylo_kingdom_rate_f16": _cat(krate_list, "<f2", 2),
        "homolog_aa_u8": _cat(homolog_list, np.uint8),
        "apc_mi_row_offsets_u32": _cat(apc_rows_list, "<u4"),
        "apc_mi_edge_dst_u16": np.array(apc_dst_list, dtype="<u2"),
        "apc_mi_edge_val_f16": np.array(apc_val_list, dtype="<f2"),
        "pvtopo_posteriors_f16": _cat(pvtopo_list, "<f2", 13),
        "dssp_3di_u8": _cat(dssp_3di_list, np.uint8),
        "hse_up_down_f16": _cat(hse_ud_list, "<f2", 2),
        "evo_clade_jump_u8": _cat(evo_jump_list, np.uint8, NUM_AA_CHANNELS),
        "evo_clade_depth_u8": _cat(evo_depth_list, np.uint8, NUM_AA_CHANNELS),
        "indel_hmm_trans_f16": _cat(indel_trans_list, "<f2", NUM_INDEL_HMM_CHANNELS),
        "indel_hmm_valid_u8": _cat(indel_valid_list, np.uint8),
        "indel_ins_aa_u8": _cat(indel_ins_aa_list, np.uint8, NUM_AA_CHANNELS),
        "partner_coord_n_ca_c_o_f32": _cat(partner_coord_list, "<f4", BACKBONE_COORD_FLOATS),
        "partner_meta_u32": _cat(partner_meta_list, "<u4"),
        "cofactor_class_mask_u16": _cat(cofactor_mask_list, "<u2"),
        "cofactor_geom_f16": _cat(cofactor_geom_list, "<f2", NUM_COFACTOR_GEOM_CHANNELS),
        "closure_3d_f16": _cat(closure_3d_list, "<f2", NUM_CLOSURE_3D_CHANNELS),
        "indel_ss_class_u8": _cat(indel_ss_list, np.uint8),
    }


def _write_synthetic_v2_shard(
    out_dir: Path,
    filename: str,
    fold_ids: list[int] | None = None,
    mutate: Callable[[dict[str, Any]], None] | None = None,
    shard_index: int = 0,
) -> dict[str, Any]:
    data = _build_synthetic_v2_data(fold_ids=fold_ids)
    if mutate is not None:
        mutate(data)

    elem_sizes = (
        PVVSHD_V2_RECORD_BYTES,
        4, 1, 1, 2, 2, 4, 1, 2, 4, 1,
        1, 2, 2, 2, 1, 4, 2, 2, 2, 1, 2,
        1, 1, 2, 1, 1, 4, 4, 2, 2, 2, 1,
    )
    assert len(elem_sizes) == PVVSHD_V2_NUM_SECTIONS

    body = bytearray()
    descs: list[tuple[int, int, int, int]] = []
    sec_manifest: list[dict[str, Any]] = []
    cursor = PVVSHD_HEADER_BYTES
    for idx, name in enumerate(SECTION_NAMES_V2):
        raw = data[name].tobytes()
        esize = elem_sizes[idx]
        off = _align64(cursor)
        body.extend(b"\x00" * (off - cursor))
        body.extend(raw)
        end = off + len(raw)
        padded_end = _align64(end)
        body.extend(b"\x00" * (padded_end - end))
        crc = crc32c(raw)
        descs.append((off, len(raw), crc, esize))
        sec_manifest.append(
            {
                "name": name,
                "offset": off,
                "byte_len": len(raw),
                "elem_size": esize,
                "dtype": str(data[name].dtype),
                "crc32c": crc,
            }
        )
        cursor = padded_end

    n_rec = len(data["records"])
    total_res = len(data["aa_u8"])
    total_3d = len(data["coord_mask_u8"])
    total_msa = len(data["deep_aa_target_f16"])
    total_apc = len(data["apc_mi_edge_dst_u16"])

    payload_sha = hashlib.sha256(body).digest()
    hdr = bytearray(PVVSHD_HEADER_BYTES)
    HEADER_PREFIX_STRUCT.pack_into(
        hdr,
        0,
        PVVSHD_V2_MAGIC,
        PVVSHD_V2_VERSION,
        shard_index,
        n_rec,
        PVVSHD_V2_NUM_SECTIONS,
        0,
        PVVSHD_V2_RECORD_BYTES,
        total_res,
        total_3d,
        total_msa,
        total_apc,
        payload_sha,
        b"\x00" * 28,
        0,
    )
    for idx, (off, blen, crc, esize) in enumerate(descs):
        SECTION_DESC_STRUCT.pack_into(hdr, 128 + idx * 24, off, blen, crc, esize)
    hdr_crc = crc32c(hdr)
    struct.pack_into("<I", hdr, 124, hdr_crc)

    full_bytes = bytes(hdr) + bytes(body)
    shard_path = out_dir / filename
    shard_path.write_bytes(full_bytes)
    return {
        "filename": filename,
        "shard_index": shard_index,
        "num_records": n_rec,
        "total_residues": total_res,
        "total_3d_residues": total_3d,
        "total_msa_residues": total_msa,
        "total_apc_edges": total_apc,
        "total_partner_residues": len(data["partner_meta_u32"]),
        "total_evo_tier_residues": len(data["evo_clade_jump_u8"]),
        "byte_len": len(full_bytes),
        "sha256_hex": hashlib.sha256(full_bytes).hexdigest(),
        "payload_sha256_hex": payload_sha.hex(),
        "header_crc32c": hdr_crc,
        "sections": sec_manifest,
    }


def _write_v2_corpus(
    root: Path,
    fold_ids: list[int] | None = None,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    entry = _write_synthetic_v2_shard(root, "shard_v2_000.pvvshd", fold_ids=fold_ids, mutate=mutate)
    manifest = {
        "format_magic": "PVVSHD02",
        "format_version": PVVSHD_V2_VERSION,
        "header_bytes": PVVSHD_HEADER_BYTES,
        "record_bytes": PVVSHD_V2_RECORD_BYTES,
        "num_sections": PVVSHD_V2_NUM_SECTIONS,
        "hub_cap": {},
        "shards": [entry],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root / entry["filename"]


class TestPvvshd02WireParityAndReader(unittest.TestCase):
    def test_raw_vep_record_v2_dtype_byte_offsets_and_constants(self) -> None:
        self.assertEqual(PVVSHD_V2_MAGIC, b"PVVSHD02")
        self.assertEqual(PVVSHD_V2_VERSION, 2)
        self.assertEqual(PVVSHD_V2_NUM_SECTIONS, 33)
        self.assertEqual(PVVSHD_V2_RECORD_BYTES, 256)
        self.assertEqual(MAX_PARTNER_RESIDUES, 256)
        self.assertEqual(RAW_VEP_RECORD_DTYPE.itemsize, 192)
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.itemsize, 256)
        self.assertEqual(len(SECTION_NAMES_V2), 33)
        self.assertEqual(SECTION_NAMES_V2[:22], SECTION_NAMES)
        self.assertEqual(
            SECTION_NAMES_V2[22:],
            (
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
            ),
        )

        # Every v1 field offset (0..192) must be bit-for-bit identical in RAW_VEP_RECORD_V2_DTYPE.
        assert RAW_VEP_RECORD_DTYPE.fields is not None
        assert RAW_VEP_RECORD_V2_DTYPE.fields is not None
        for name, (v1_dt, v1_off) in RAW_VEP_RECORD_DTYPE.fields.items():
            v2_dt, v2_off = RAW_VEP_RECORD_V2_DTYPE.fields[name]
            self.assertEqual(v1_dt, v2_dt, msg=f"dtype mismatch for field {name}")
            self.assertEqual(v1_off, v2_off, msg=f"offset mismatch for field {name}")

        # Exact Rust `offset_of!(RawVepRecordV2, ...)` parity.
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["partner_offset"][1], 192)
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["partner_offset"][0], np.dtype("<u8"))
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["evo_tier_res_offset"][1], 200)
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["evo_tier_res_offset"][0], np.dtype("<u8"))
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["partner_count"][1], 208)
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["partner_count"][0], np.dtype("<u2"))
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["reserved_v2"][1], 210)
        self.assertEqual(RAW_VEP_RECORD_V2_DTYPE.fields["reserved_v2"][0], np.dtype(("u1", (46,))))

        # Additive AuxPresenceFlags bits 17..=20 and 10-bit CofactorPocketBits.
        self.assertEqual(int(AuxPresenceFlags.HAS_PARTNER_3D), 1 << 17)
        self.assertEqual(int(AuxPresenceFlags.HAS_COFACTOR_3D), 1 << 18)
        self.assertEqual(int(AuxPresenceFlags.HAS_CLADE_JUMP), 1 << 19)
        self.assertEqual(int(AuxPresenceFlags.HAS_INDEL_HMM), 1 << 20)
        self.assertEqual(int(CofactorPocketBits.KNOWN_MASK), 0x03FF)
        self.assertEqual(int(CofactorPocketBits.HAS_BACKBONE_DONOR), 1 << 9)

    def test_v1_backwards_compatibility_returns_none_for_v2_accessors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _write_synthetic_v1_shard(root, "shard_v1_000.pvvshd", [0, 1])
            manifest = {
                "format_magic": "PVVSHD01",
                "format_version": PVVSHD_VERSION,
                "hub_cap": {},
                "shards": [entry],
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            summary = verify_pvvshd_corpus(root)
            self.assertEqual(summary.format_version, 1)
            self.assertEqual(summary.total_records, 2)
            self.assertTrue(summary.zero_copy_owndata_false)

            with PvvshdCorpus(root, verify_checksums=True) as corpus:
                self.assertEqual(corpus.format_version, 1)
                self.assertEqual(corpus.shards[0].format_version, 1)
                s0 = corpus[0]
                self.assertIsNone(s0.evo_clade_jump_u8(MsaDepthTier.FULL))
                self.assertIsNone(s0.evo_clade_depth_u8(MsaDepthTier.FULL))
                self.assertIsNone(s0.indel_hmm_trans_f16)
                self.assertIsNone(s0.indel_hmm_valid_u8)
                self.assertIsNone(s0.indel_ins_aa_u8)
                self.assertIsNone(s0.partner_coord_n_ca_c_o_f32)
                self.assertIsNone(s0.partner_meta_u32)
                self.assertIsNone(s0.cofactor_class_mask_u16)
                self.assertIsNone(s0.cofactor_geom_f16)
                self.assertIsNone(s0.closure_3d_f16)
                self.assertIsNone(s0.indel_ss_class_u8)
                del s0

    def test_v2_roundtrip_zero_copy_multimodal_and_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_v2_corpus(root, fold_ids=[0, 1, 2])

            summary = verify_pvvshd_corpus(root)
            self.assertEqual(summary.format_version, 2)
            self.assertEqual(summary.shards_verified, 1)
            self.assertEqual(summary.total_records, 3)
            self.assertTrue(summary.zero_copy_owndata_false)
            self.assertEqual(summary.overlap_u30_cid, 0)
            self.assertEqual(summary.overlap_sprot_cid, 0)
            self.assertEqual(summary.overlap_seq_hash64, 0)
            self.assertEqual(summary.overlap_non_hub_cath_h_key, 0)
            self.assertEqual(summary.overlap_non_hub_pfam_clan_id, 0)
            self.assertEqual(summary.overlap_non_hub_pfam_fam_id, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = verify_main([str(root), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["format_version"], 2)
            self.assertTrue(parsed["zero_copy_owndata_false"])

            with PvvshdCorpus(root, verify_checksums=True) as corpus:
                self.assertEqual(corpus.format_version, 2)
                shard = corpus.shards[0]
                self.assertEqual(shard.format_version, 2)
                self.assertEqual(len(shard.sections), 33)

                # Record 0: Full multimodal (3D + MSA with 2 distinct tiers + 4 partners + cofactor + closure)
                s0 = corpus[0]
                self.assertEqual(s0.accession, "V2SYNTH_000")

                j_shallow = s0.evo_clade_jump_u8(MsaDepthTier.SHALLOW)
                j_full = s0.evo_clade_jump_u8(MsaDepthTier.FULL)
                d_shallow = s0.evo_clade_depth_u8(MsaDepthTier.SHALLOW)
                d_full = s0.evo_clade_depth_u8(MsaDepthTier.FULL)
                assert j_shallow is not None and j_full is not None
                assert d_shallow is not None and d_full is not None
                self.assertEqual(j_shallow.shape, (36, 20))
                self.assertEqual(j_full.shape, (36, 20))
                self.assertEqual(j_shallow.dtype, np.uint8)
                self.assertEqual(int(j_shallow[0, 1]), 180)
                self.assertEqual(int(j_full[0, 1]), 200)
                self.assertEqual(int(d_shallow[0, 1]), 110)
                self.assertEqual(int(d_full[0, 1]), 125)
                self.assertFalse(j_shallow.flags.owndata)
                self.assertFalse(j_full.flags.owndata)
                self.assertFalse(d_shallow.flags.owndata)
                self.assertFalse(d_full.flags.owndata)

                trans = s0.indel_hmm_trans_f16
                valid = s0.indel_hmm_valid_u8
                ins_aa = s0.indel_ins_aa_u8
                assert trans is not None and valid is not None and ins_aa is not None
                self.assertEqual(trans.shape, (36, 4))
                self.assertEqual(trans.dtype, np.float16)
                self.assertEqual(valid.shape, (36,))
                self.assertEqual(ins_aa.shape, (36, 20))
                self.assertEqual(int(valid[1]), 0b1101)
                self.assertAlmostEqual(float(trans[1, 0]), 0.10, places=2)
                self.assertEqual(float(trans[1, 1]), 0.0)
                self.assertEqual(int(ins_aa[1].sum()), 255)
                self.assertFalse(trans.flags.owndata)
                self.assertFalse(valid.flags.owndata)
                self.assertFalse(ins_aa.flags.owndata)

                p_coords = s0.partner_coord_n_ca_c_o_f32
                p_meta = s0.partner_meta_u32
                assert p_coords is not None and p_meta is not None
                self.assertEqual(p_coords.shape, (4, 4, 3))
                self.assertEqual(p_coords.dtype, np.float32)
                self.assertEqual(p_meta.shape, (4,))
                self.assertEqual(p_meta.dtype, np.uint32)
                self.assertEqual(int(p_meta[0] & 0xFFFF), 1)
                self.assertEqual(int(p_meta[0] >> 16), 10)
                self.assertEqual(int(p_meta[2] & 0xFFFF), 2)
                self.assertEqual(int(p_meta[2] >> 16), 5)
                self.assertFalse(p_coords.flags.owndata)
                self.assertFalse(p_meta.flags.owndata)

                cof_mask = s0.cofactor_class_mask_u16
                cof_geom = s0.cofactor_geom_f16
                closure = s0.closure_3d_f16
                indel_ss = s0.indel_ss_class_u8
                assert cof_mask is not None and cof_geom is not None
                assert closure is not None and indel_ss is not None
                self.assertEqual(cof_mask.shape, (36,))
                self.assertEqual(cof_mask.dtype, np.uint16)
                self.assertEqual(cof_geom.shape, (36, 2))
                self.assertEqual(cof_geom.dtype, np.float16)
                self.assertEqual(closure.shape, (36, 5))
                self.assertEqual(closure.dtype, np.float16)
                self.assertEqual(indel_ss.shape, (36,))
                self.assertEqual(indel_ss.dtype, np.uint8)
                self.assertAlmostEqual(float(cof_geom[4, 0]), 0.40, places=2)
                self.assertAlmostEqual(float(closure[5, 2]), 0.75, places=2)
                self.assertEqual(int(indel_ss[5]), 4 | INDEL_SS_CA_BRIDGE_VALID_BIT)
                self.assertFalse(cof_mask.flags.owndata)
                self.assertFalse(cof_geom.flags.owndata)
                self.assertFalse(closure.flags.owndata)
                self.assertFalse(indel_ss.flags.owndata)

                # Record 1: MSA-only (no 3D, no partner)
                s1 = corpus[1]
                self.assertIsNone(s1.coord_n_ca_c_o_f32)
                self.assertIsNone(s1.partner_coord_n_ca_c_o_f32)
                self.assertIsNone(s1.partner_meta_u32)
                self.assertIsNone(s1.cofactor_class_mask_u16)
                self.assertIsNone(s1.cofactor_geom_f16)
                self.assertIsNone(s1.closure_3d_f16)
                self.assertIsNone(s1.indel_ss_class_u8)
                self.assertIsNotNone(s1.evo_clade_jump_u8(MsaDepthTier.FULL))
                self.assertIsNotNone(s1.indel_hmm_trans_f16)

                # Record 2: 3D-only monomer (no MSA, no partner)
                s2 = corpus[2]
                self.assertIsNotNone(s2.coord_n_ca_c_o_f32)
                self.assertIsNotNone(s2.cofactor_class_mask_u16)
                self.assertIsNotNone(s2.closure_3d_f16)
                self.assertIsNone(s2.partner_coord_n_ca_c_o_f32)
                self.assertIsNone(s2.evo_clade_jump_u8(MsaDepthTier.FULL))
                self.assertIsNone(s2.evo_clade_depth_u8(MsaDepthTier.FULL))
                self.assertIsNone(s2.indel_hmm_trans_f16)
                self.assertIsNone(s2.indel_hmm_valid_u8)
                self.assertIsNone(s2.indel_ins_aa_u8)

                # Release mmap-backed views before testing PvvshdTorchDataset and closing corpus.
                del (
                    j_shallow, j_full, d_shallow, d_full,
                    trans, valid, ins_aa, p_coords, p_meta,
                    cof_mask, cof_geom, closure, indel_ss,
                    s0, s1, s2, shard,
                )

                fake_torch = types.SimpleNamespace(from_numpy=lambda arr: arr)
                prev_torch = sys.modules.get("torch")
                sys.modules["torch"] = fake_torch  # type: ignore[assignment]
                try:
                    ds = PvvshdTorchDataset(corpus)
                    item0 = ds[0]
                    self.assertEqual(item0["partner_coord_n_ca_c_o_f32"].shape, (4, 4, 3))
                    self.assertEqual(item0["partner_meta_u32"].dtype, np.int64)
                    self.assertEqual(item0["cofactor_class_mask_u16"].dtype, np.int32)
                    self.assertEqual(item0["closure_3d_f16"].shape, (36, 5))
                    self.assertEqual(item0["indel_hmm_trans_f16"].shape, (36, 4))
                    del item0, ds
                finally:
                    if prev_torch is None:
                        sys.modules.pop("torch", None)
                    else:
                        sys.modules["torch"] = prev_torch

    def test_header_mismatch_and_crc_corruption_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = _write_v2_corpus(root, fold_ids=[0])
            orig = p.read_bytes()

            def _repack_hdr(mut_fn: Callable[[bytearray], None]) -> Path:
                raw = bytearray(orig)
                mut_fn(raw)
                hdr = bytearray(raw[:PVVSHD_HEADER_BYTES])
                hdr[124:128] = b"\x00\x00\x00\x00"
                struct.pack_into("<I", hdr, 124, crc32c(hdr))
                raw[:PVVSHD_HEADER_BYTES] = hdr
                out = root / "bad.pvvshd"
                out.write_bytes(raw)
                return out

            # 1. Mismatched magic/version: PVVSHD02 magic with version=1
            bad = _repack_hdr(lambda r: struct.pack_into("<I", r, 8, 1))
            with self.assertRaises(ValueError):
                PvvshdShard(bad)

            # 2. Mismatched num_sections: PVVSHD02 with num_sections=22
            bad = _repack_hdr(lambda r: struct.pack_into("<I", r, 20, 22))
            with self.assertRaises(ValueError):
                PvvshdShard(bad)

            # 3. Mismatched record_bytes: PVVSHD02 with record_bytes=192
            bad = _repack_hdr(lambda r: struct.pack_into("<I", r, 28, 192))
            with self.assertRaises(ValueError):
                PvvshdShard(bad)

            # 4. Header CRC-32C corruption (without recomputing header CRC)
            raw_hdr_bad = bytearray(orig)
            raw_hdr_bad[124] ^= 0xFF
            bad_hdr_crc = root / "bad_hdr_crc.pvvshd"
            bad_hdr_crc.write_bytes(raw_hdr_bad)
            with self.assertRaises(ValueError):
                PvvshdShard(bad_hdr_crc, verify_checksums=False)

            # 5. Section #32 CRC-32C corruption
            off32, blen32, _, _ = SECTION_DESC_STRUCT.unpack_from(orig, 128 + 32 * 24)
            self.assertGreater(blen32, 0)
            raw_sec_bad = bytearray(orig)
            raw_sec_bad[off32] ^= 0x01
            bad_sec = root / "bad_sec32.pvvshd"
            bad_sec.write_bytes(raw_sec_bad)
            with self.assertRaises(ValueError):
                PvvshdShard(bad_sec, verify_checksums=True)

            # 6. payload_sha256 mismatch with valid section CRCs
            bad_sha = _repack_hdr(lambda r: r.__setitem__(64, r[64] ^ 0xFF))
            with self.assertRaises(ValueError):
                PvvshdShard(bad_sha, verify_checksums=True)

    def test_mixed_version_corpus_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            e_v1 = _write_synthetic_v1_shard(root, "shard_000.pvvshd", [0])
            e_v2 = _write_synthetic_v2_shard(root, "shard_001.pvvshd", [1], shard_index=1)
            # Omit manifest format_version/format_magic to specifically exercise mixed-shard detection.
            manifest = {"hub_cap": {}, "shards": [e_v1, e_v2]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "mixed shard format versions"):
                PvvshdCorpus(root)
            with self.assertRaisesRegex(ValueError, "mixed shard format versions"):
                verify_pvvshd_corpus(root)

            # Also reject manifest declaring v2 when shard is v1.
            manifest_mismatch = {
                "format_magic": "PVVSHD02",
                "format_version": 2,
                "hub_cap": {},
                "shards": [e_v1],
            }
            (root / "manifest.json").write_text(json.dumps(manifest_mismatch), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "format_version"):
                PvvshdCorpus(root)
            with self.assertRaisesRegex(ValueError, "format_version"):
                verify_pvvshd_corpus(root)

    def test_v2_invariant_validator_failure_modes(self) -> None:
        cases: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
            (
                "reserved_v2_nonzero",
                lambda d: d["records"]["reserved_v2"].__setitem__((0, 0), 1),
            ),
            (
                "evo_depth_nonzero_where_jump_zero",
                lambda d: d["evo_clade_depth_u8"].__setitem__((0, 0), 42),
            ),
            (
                "indel_valid_reserved_bit",
                lambda d: d["indel_hmm_valid_u8"].__setitem__(1, 0x10),
            ),
            (
                "indel_trans_masked_nonzero",
                lambda d: d["indel_hmm_trans_f16"].__setitem__((1, 1), np.float16(0.25)),
            ),
            (
                "indel_trans_out_of_range",
                lambda d: d["indel_hmm_trans_f16"].__setitem__((1, 0), np.float16(1.25)),
            ),
            (
                "indel_trans_nan",
                lambda d: d["indel_hmm_trans_f16"].__setitem__((1, 0), np.float16(np.nan)),
            ),
            (
                "indel_ins_aa_bad_simplex_sum",
                lambda d: d["indel_ins_aa_u8"].__setitem__((1, 0), 100),
            ),
            (
                "partner_count_exceeds_256",
                lambda d: d["records"].__setitem__(0, _with_field(d["records"][0], "partner_count", 257)),
            ),
            (
                "partner_count_zero_with_offset",
                lambda d: d["records"].__setitem__(1, _with_field(d["records"][1], "partner_offset", 0)),
            ),
            (
                "partner_coord_nan",
                lambda d: d["partner_coord_n_ca_c_o_f32"].__setitem__((0, 0), np.float32(np.nan)),
            ),
            (
                "partner_chain_id_zero",
                lambda d: d["partner_meta_u32"].__setitem__(0, np.uint32(0 | (10 << 16))),
            ),
            (
                "partner_meta_unsorted",
                lambda d: d["partner_meta_u32"].__setitem__(0, np.uint32(3 | (1 << 16))),
            ),
            (
                "cofactor_mask_unknown_bit",
                lambda d: d["cofactor_class_mask_u16"].__setitem__(4, np.uint16(1 << 10)),
            ),
            (
                "cofactor_geom_nonzero_when_mask_zero",
                lambda d: d["cofactor_geom_f16"].__setitem__((2, 0), np.float16(0.2)),
            ),
            (
                "cofactor_geom_out_of_range",
                lambda d: d["cofactor_geom_f16"].__setitem__((4, 0), np.float16(1.5)),
            ),
            (
                "closure_bridge_out_of_range",
                lambda d: d["closure_3d_f16"].__setitem__((5, 0), np.float16(2.0)),
            ),
            (
                "closure_cv_out_of_range",
                lambda d: d["closure_3d_f16"].__setitem__((5, 2), np.float16(1.25)),
            ),
            (
                "closure_nonzero_on_unmodeled",
                lambda d: d["closure_3d_f16"].__setitem__((0, 2), np.float16(0.1)),
            ),
            (
                "indel_ss_nonzero_on_unmodeled",
                lambda d: d["indel_ss_class_u8"].__setitem__(0, 1),
            ),
            (
                "closure_bridge_nonzero_when_invalid_bridge",
                lambda d: d["closure_3d_f16"].__setitem__((1, 0), np.float16(0.5)),
            ),
            (
                "indel_ss_code_gt_6",
                lambda d: d["indel_ss_class_u8"].__setitem__(5, 7),
            ),
            (
                "evo_tier_offset_set_without_msa",
                lambda d: d["records"].__setitem__(2, _with_field(d["records"][2], "evo_tier_res_offset", 0)),
            ),
            (
                "cross_fold_u30_leakage",
                lambda d: d["records"].__setitem__(1, _with_field(d["records"][1], "u30_cid", int(d["records"][0]["u30_cid"]))),
            ),
        ]

        for name, mut_fn in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _write_v2_corpus(root, fold_ids=[0, 1, 2], mutate=mut_fn)
                with self.assertRaises(ValueError, msg=f"validator failed to reject {name}"):
                    verify_pvvshd_corpus(root)

    def test_zero_torch_import_isolation(self) -> None:
        code = (
            "import sys; "
            "import vep_train; "
            "import vep_train.constants; "
            "import vep_train.dataset; "
            "import vep_train.verify_shards; "
            "assert 'torch' not in sys.modules, f'torch unexpectedly imported: {sys.modules[\"torch\"]}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_python_310_syntax_compatibility(self) -> None:
        pkg_dir = Path(__file__).resolve().parents[1]
        targets = (
            pkg_dir / "__init__.py",
            pkg_dir / "constants.py",
            pkg_dir / "dataset.py",
            pkg_dir / "verify_shards.py",
            Path(__file__).resolve(),
        )
        for path in targets:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path), feature_version=(3, 10))


def _with_field(rec: np.void, field: str, value: Any) -> np.void:
    out = rec.copy()
    out[field] = value
    return out


if __name__ == "__main__":
    unittest.main()
