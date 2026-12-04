# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the zero-copy PVVSHD01 mmap reader and verifier (stdlib + numpy only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from vep_train.constants import (
    AuxPresenceFlags,
    HEADER_PREFIX_STRUCT,
    MsaDepthTier,
    NO_OFFSET,
    PVVSHD_HEADER_BYTES,
    PVVSHD_MAGIC,
    PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_VERSION,
    RAW_VEP_RECORD_DTYPE,
    ResidueAuxBits,
    SECTION_DESC_STRUCT,
    SECTION_NAMES,
    StructureModality,
    VepCorpusStratum,
    crc32c,
)
from vep_train.dataset import PvvshdCorpus, PvvshdShard
from vep_train.verify_shards import verify_pvvshd_corpus


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _write_synthetic_shard(out_dir: Path, filename: str, fold_ids: list[int]) -> dict:
    n_rec = len(fold_ids)
    seq_len = 36
    records = np.zeros(n_rec, dtype=RAW_VEP_RECORD_DTYPE)
    acc_offsets = [0]
    acc_bytes = bytearray()

    aa_list = []
    aux_flags_list = []
    aux_cont_list = []
    coord_list = []
    cmask_list = []
    cqual_list = []
    shells_list = []
    scalars_list = []
    deep_aa_list = []
    krate_list = []
    homolog_list = []
    apc_rows_list = []
    apc_dst_list = []
    apc_val_list = []
    pvtopo_list = []
    dssp_3di_list = []
    hse_ud_list = []

    for i, fold in enumerate(fold_ids):
        acc = f"SYNTH_{i:03d}"
        acc_bytes.extend(acc.encode("utf-8"))
        acc_offsets.append(len(acc_bytes))

        rec = records[i]
        rec["res_offset"] = i * seq_len
        rec["coord_offset"] = i * seq_len
        rec["sec_conf_offset"] = NO_OFFSET
        rec["msa_res_offset"] = i * seq_len
        rec["shell_block_offset"] = i * seq_len
        rec["tier_scalar_offset"] = i * seq_len
        rec["homolog_offset"] = i * seq_len
        rec["apc_row_offset"] = i * (seq_len + 1)
        rec["pvtopo_offset"] = i * seq_len
        rec["seq_hash64"] = 1000 + i
        rec["u30_cid"] = 10 + i
        rec["sprot_cid"] = 200 + i
        rec["pfam_fam_id"] = 300 + i
        rec["pfam_clan_id"] = 400 + i
        rec["seq_len"] = seq_len
        rec["fold_id"] = fold
        rec["stratum"] = int(VepCorpusStratum.PDB100)
        rec["modality"] = int(StructureModality.EXPERIMENTAL)
        rec["num_conformers"] = 1
        rec["num_distinct_tiers"] = 1
        rec["tier_dedup_map"] = np.array([0, 0, 0], dtype=np.uint8)
        rec["shell_present_mask"] = 1
        rec["homolog_count"] = 1
        rec["aux_flags"] = int(
            AuxPresenceFlags.HAS_3D_COORDS
            | AuxPresenceFlags.HAS_3D_GEOM_TRACKS
            | AuxPresenceFlags.HAS_MSA
            | AuxPresenceFlags.HAS_HOMOLOGS
            | AuxPresenceFlags.PVTOPO_V2
        )

        aa_list.append(np.arange(seq_len, dtype=np.uint8) % 20)
        aux_flags_arr = np.full(seq_len, int(ResidueAuxBits.HAS_MSA_COL), dtype="<u2")
        aux_flags_arr[4] |= int(ResidueAuxBits.SPROT_DISULFID | ResidueAuxBits.SPROT_PTM)
        aux_flags_list.append(aux_flags_arr)
        aux_cont_list.append(np.full((seq_len, 4), 0.1, dtype="<f2"))
        coord_list.append(np.ones((seq_len, 12), dtype="<f4"))
        cmask_list.append(np.ones(seq_len, dtype=np.uint8))
        cqual_list.append(np.zeros(seq_len, dtype="<f2"))
        dssp_3di_list.append(np.full(seq_len, (1 | (7 << 2)), dtype=np.uint8))
        hse_ud_list.append(np.full((seq_len, 2), 0.375, dtype="<f2"))

        shell_row = np.zeros((seq_len, 20), dtype=np.uint8)
        shell_row[:, 0] = 255
        shells_list.append(shell_row)
        scalars_list.append(np.full((seq_len, 4), 0.5, dtype="<f2"))
        deep_aa_list.append(np.full((seq_len, 20), 0.05, dtype="<f2"))
        krate_list.append(np.full((seq_len, 2), 0.5, dtype="<f2"))
        homolog_list.append(np.ones(seq_len, dtype=np.uint8))

        ebase = len(apc_dst_list)
        row_offs = np.full(seq_len + 1, ebase, dtype="<u4")
        row_offs[3:] = ebase + 1
        apc_rows_list.append(row_offs)
        apc_dst_list.append(np.uint16(15))
        apc_val_list.append(np.float16(0.35))
        pvtopo_list.append(np.full((seq_len, 13), 1.0 / 13.0, dtype="<f2"))

    payloads: list[tuple[bytes, int]] = [
        (records.tobytes(), PVVSHD_RECORD_BYTES),
        (np.array(acc_offsets, dtype="<u4").tobytes(), 4),
        (bytes(acc_bytes), 1),
        (np.concatenate(aa_list).tobytes(), 1),
        (np.concatenate(aux_flags_list).tobytes(), 2),
        (np.concatenate(aux_cont_list).tobytes(), 2),
        (np.concatenate(coord_list).tobytes(), 4),
        (np.concatenate(cmask_list).tobytes(), 1),
        (np.concatenate(cqual_list).tobytes(), 2),
        (b"", 4),
        (b"", 1),
        (np.concatenate(shells_list).tobytes(), 1),
        (np.concatenate(scalars_list).tobytes(), 2),
        (np.concatenate(deep_aa_list).tobytes(), 2),
        (np.concatenate(krate_list).tobytes(), 2),
        (np.concatenate(homolog_list).tobytes(), 1),
        (np.concatenate(apc_rows_list).tobytes(), 4),
        (np.array(apc_dst_list, dtype="<u2").tobytes(), 2),
        (np.array(apc_val_list, dtype="<f2").tobytes(), 2),
        (np.concatenate(pvtopo_list).tobytes(), 2),
        (np.concatenate(dssp_3di_list).tobytes(), 1),
        (np.concatenate(hse_ud_list).tobytes(), 2),
    ]
    assert len(payloads) == PVVSHD_NUM_SECTIONS

    body = bytearray()
    descs = []
    sec_manifest = []
    cursor = PVVSHD_HEADER_BYTES
    for idx, (raw, esize) in enumerate(payloads):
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
                "name": SECTION_NAMES[idx],
                "offset": off,
                "byte_len": len(raw),
                "elem_size": esize,
                "dtype": "synthetic",
                "crc32c": crc,
            }
        )
        cursor = padded_end

    payload_sha = hashlib.sha256(body).digest()
    hdr = bytearray(PVVSHD_HEADER_BYTES)
    HEADER_PREFIX_STRUCT.pack_into(
        hdr,
        0,
        PVVSHD_MAGIC,
        PVVSHD_VERSION,
        0,
        n_rec,
        PVVSHD_NUM_SECTIONS,
        0,
        PVVSHD_RECORD_BYTES,
        n_rec * seq_len,
        n_rec * seq_len,
        n_rec * seq_len,
        len(apc_dst_list),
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
        "shard_index": 0,
        "num_records": n_rec,
        "total_residues": n_rec * seq_len,
        "total_3d_residues": n_rec * seq_len,
        "total_msa_residues": n_rec * seq_len,
        "total_apc_edges": len(apc_dst_list),
        "byte_len": len(full_bytes),
        "sha256_hex": hashlib.sha256(full_bytes).hexdigest(),
        "payload_sha256_hex": payload_sha.hex(),
        "header_crc32c": hdr_crc,
        "sections": sec_manifest,
    }


class TestPvvshdDatasetAndVerifier(unittest.TestCase):
    def test_zero_copy_mmap_and_verifier_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _write_synthetic_shard(root, "shard_gen_000.pvvshd", [0, 1, 2])
            manifest = {
                "format_magic": "PVVSHD01",
                "format_version": PVVSHD_VERSION,
                "hub_cap": {},
                "shards": [entry],
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            summary = verify_pvvshd_corpus(root)
            self.assertTrue(summary.zero_copy_owndata_false)
            self.assertEqual(summary.total_records, 3)
            self.assertEqual(summary.overlap_u30_cid, 0)
            self.assertEqual(summary.overlap_non_hub_pfam_fam_id, 0)

            with PvvshdCorpus(root, folds={0, 2}, verify_checksums=True) as corpus:
                self.assertEqual(len(corpus), 2)
                s0 = corpus[0]
                self.assertEqual(s0.accession, "SYNTH_000")
                self.assertFalse(s0.aa_u8.flags.owndata)
                self.assertFalse(s0.coord_n_ca_c_o_f32.flags.owndata)
                self.assertIsNotNone(s0.dssp_3di_u8)
                self.assertFalse(s0.dssp_3di_u8.flags.owndata)
                self.assertEqual(int(s0.dssp_3di_u8[0]) & 0x03, 1)
                self.assertEqual((int(s0.dssp_3di_u8[0]) >> 2) & 0x1F, 7)
                self.assertIsNotNone(s0.hse_up_down_f16)
                self.assertFalse(s0.hse_up_down_f16.flags.owndata)
                self.assertAlmostEqual(float(s0.hse_up_down_f16[0, 0]), 0.375, places=3)
                self.assertNotEqual(int(s0.aux_site_flags_u16[4]) & int(ResidueAuxBits.SPROT_DISULFID), 0)
                self.assertNotEqual(int(s0.aux_site_flags_u16[4]) & int(ResidueAuxBits.SPROT_PTM), 0)
                shell = s0.shell_profile_u8(MsaDepthTier.FULL, 0)
                self.assertIsNotNone(shell)
                self.assertFalse(shell.flags.owndata)
                self.assertEqual(int(shell[0].sum()), 255)
                csr = s0.apc_mi_csr(MsaDepthTier.FULL)
                self.assertIsNotNone(csr)
                self.assertEqual(csr.base_offset, 0)
                self.assertEqual(list(csr.edge_dst), [15])
                nbrs0, vals0 = csr.neighbors(2)
                self.assertEqual(list(nbrs0), [15])
                self.assertFalse(nbrs0.flags.owndata)
                self.assertFalse(vals0.flags.owndata)

                # Verify record index > 0 where shard-global e_start > 0!
                s1 = corpus[1]
                self.assertEqual(s1.accession, "SYNTH_002")
                csr1 = s1.apc_mi_csr(MsaDepthTier.FULL)
                self.assertIsNotNone(csr1)
                self.assertGreater(csr1.base_offset, 0)
                nbrs1, vals1 = csr1.neighbors(2)
                self.assertEqual(list(nbrs1), [15])
                self.assertFalse(nbrs1.flags.owndata)
                del nbrs1, vals1, csr1, s1, nbrs0, vals0, csr, shell, s0

                # Verify PvvshdTorchDataset.__getitem__ exposes aux_site_flags_u16 (as int32) + 3D geom tracks.
                import types
                import sys
                from vep_train.dataset import PvvshdTorchDataset

                fake_torch = types.SimpleNamespace(from_numpy=lambda arr: arr)
                prev_torch = sys.modules.get("torch")
                sys.modules["torch"] = fake_torch  # type: ignore[assignment]
                try:
                    ds = PvvshdTorchDataset(corpus)
                    item = ds[0]
                    self.assertEqual(item["aux_site_flags_u16"].dtype, np.int32)
                    self.assertNotEqual(
                        int(item["aux_site_flags_u16"][4]) & int(ResidueAuxBits.SPROT_DISULFID),
                        0,
                    )
                    self.assertEqual(item["dssp_3di_u8"].shape, (36,))
                    self.assertEqual(item["hse_up_down_f16"].shape, (36, 2))
                    del item, ds
                finally:
                    if prev_torch is None:
                        sys.modules.pop("torch", None)
                    else:
                        sys.modules["torch"] = prev_torch

    def test_crc32c_known_vector_and_corruption_detection(self) -> None:
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _write_synthetic_shard(root, "shard_corrupt_000.pvvshd", [0])
            p = root / entry["filename"]
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0xFF
            p.write_bytes(raw)
            with self.assertRaises(ValueError):
                PvvshdShard(p, verify_checksums=True)


if __name__ == "__main__":
    unittest.main()
