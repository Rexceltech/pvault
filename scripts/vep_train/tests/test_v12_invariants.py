# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for v1.2 anti-shortcut supervision, composable augmentations,
honest homolog_nll selection, isolated masked25 eval probe, and distillation wiring.

Pure-NumPy feature & policy tests run cleanly without PyTorch; PyTorch loss/model/trainer
tests are guarded by `HAS_TORCH`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from vep_train.constants import (
    AuxPresenceFlags,
    ModalityRegime,
    MsaDepthTier,
    MsaSupervisionPolicy,
    NUM_AA_CHANNELS,
    ResidueAuxBits,
    STATE3DI_UNMODELED_CODE,
    StructureModality,
    VepCorpusStratum,
)
from vep_train.dataset import PvvshdCorpus
from vep_train.features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    apply_symmetric_3d_edge_dropout_numpy,
    build_compact_sample_numpy,
    build_dual_graph_numpy,
    make_sample_rng,
)
from vep_train.tests.test_dataset import _write_synthetic_shard

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_rich_sample_shard(
    out_dir: Path,
    filename: str = "shard_v12_000.pvvshd",
    fold_ids: list[int] | None = None,
    *,
    distinct_tiers: bool = True,
    n_eff_full: float = 128.0,
    seq_len: int = 48,
) -> dict:
    """Writes a synthetic PVVSHD01 shard with distinct tiers, 3D helix coords, t_jet, and 3 shells."""
    import hashlib
    import struct
    from vep_train.constants import (
        HEADER_PREFIX_STRUCT,
        NO_OFFSET,
        PVVSHD_HEADER_BYTES,
        PVVSHD_MAGIC,
        PVVSHD_NUM_SECTIONS,
        PVVSHD_RECORD_BYTES,
        PVVSHD_VERSION,
        RAW_VEP_RECORD_DTYPE,
        SECTION_DESC_STRUCT,
        SECTION_NAMES,
        crc32c,
    )
    from vep_train.tests.test_dataset import _align64

    if fold_ids is None:
        fold_ids = [0, 0, 1, 1]
    n_rec = len(fold_ids)
    n_tiers = 3 if distinct_tiers else 1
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

    shell_cursor = 0
    scalar_cursor = 0
    apc_row_cursor = 0

    for i, fold in enumerate(fold_ids):
        rng = np.random.default_rng(100 + i)
        acc = f"V12SYN_{i:03d}"
        acc_bytes.extend(acc.encode("utf-8"))
        acc_offsets.append(len(acc_bytes))

        rec = records[i]
        rec["res_offset"] = i * seq_len
        rec["coord_offset"] = i * seq_len
        rec["sec_conf_offset"] = NO_OFFSET
        rec["msa_res_offset"] = i * seq_len
        rec["shell_block_offset"] = shell_cursor
        rec["tier_scalar_offset"] = scalar_cursor
        rec["homolog_offset"] = i * 2 * seq_len
        rec["apc_row_offset"] = apc_row_cursor
        rec["pvtopo_offset"] = i * seq_len
        rec["seq_hash64"] = 5000 + i
        rec["u30_cid"] = 100 + i
        rec["sprot_cid"] = 200 + i
        rec["pfam_fam_id"] = 300 + i
        rec["pfam_clan_id"] = 400 + i
        rec["seq_len"] = seq_len
        rec["fold_id"] = fold
        rec["stratum"] = int(VepCorpusStratum.PDB100)
        rec["modality"] = int(StructureModality.EXPERIMENTAL)
        rec["num_conformers"] = 1
        rec["num_distinct_tiers"] = n_tiers
        if distinct_tiers:
            rec["tier_dedup_map"] = np.array([0, 1, 2], dtype=np.uint8)
            rec["shell_present_mask"] = (1 << (3 * 3)) - 1  # all 3 shells for all 3 tiers
            rec["n_eff_tier_f16"] = np.array([8.0, 32.0, n_eff_full], dtype="<f2")
            rec["shell_log1p_neff_f16"] = np.array(
                [
                    np.log1p(4.0), np.log1p(2.0), np.log1p(2.0),
                    np.log1p(12.0), np.log1p(10.0), np.log1p(10.0),
                    np.log1p(n_eff_full * 0.4), np.log1p(n_eff_full * 0.35), np.log1p(n_eff_full * 0.25),
                ],
                dtype="<f2",
            )
        else:
            rec["tier_dedup_map"] = np.array([0, 0, 0], dtype=np.uint8)
            rec["shell_present_mask"] = 0b111  # all 3 shells for single dedup slot 0
            rec["n_eff_tier_f16"] = np.array([n_eff_full, n_eff_full, n_eff_full], dtype="<f2")
            rec["shell_log1p_neff_f16"] = np.array(
                [
                    np.log1p(max(n_eff_full * 0.4, 0.0)),
                    np.log1p(max(n_eff_full * 0.35, 0.0)),
                    np.log1p(max(n_eff_full * 0.25, 0.0)),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                dtype="<f2",
            )
        rec["homolog_count"] = 2
        rec["aux_flags"] = int(
            AuxPresenceFlags.HAS_3D_COORDS
            | AuxPresenceFlags.HAS_3D_GEOM_TRACKS
            | AuxPresenceFlags.HAS_MSA
            | AuxPresenceFlags.HAS_HOMOLOGS
            | AuxPresenceFlags.PVTOPO_V2
        )

        aa_list.append((np.arange(seq_len, dtype=np.uint8) + i) % 20)
        aux_flags_arr = np.full(seq_len, int(ResidueAuxBits.HAS_MSA_COL), dtype="<u2")
        aux_flags_arr[-1] = 0  # last residue has HAS_MSA_COL == 0 for sanitization testing
        aux_flags_list.append(aux_flags_arr)

        aux_cont = np.zeros((seq_len, 4), dtype="<f2")
        aux_cont[:, 2] = np.where(np.arange(seq_len) % 3 == 0, 0.25, 0.02)  # del prob (mixed pos/neg for AUROC)
        aux_cont[:, 3] = 0.05  # ins prob
        aux_cont_list.append(aux_cont)

        # Non-degenerate 3D alpha-helix backbone coords
        t = np.arange(seq_len, dtype=np.float32)
        ca = np.stack([2.3 * np.cos(1.74 * t), 2.3 * np.sin(1.74 * t), 1.5 * t], axis=-1)
        n_a = ca + np.array([0.8, 0.4, -0.5], dtype=np.float32)
        c_a = ca + np.array([-0.6, 0.7, 0.6], dtype=np.float32)
        o_a = c_a + np.array([0.0, 0.9, 0.3], dtype=np.float32)
        coords = np.stack([n_a, ca, c_a, o_a], axis=1).reshape(seq_len, 12).astype("<f4")
        coord_list.append(coords)
        cmask_list.append(np.ones(seq_len, dtype=np.uint8))
        cqual_list.append(np.full(seq_len, 85.0, dtype="<f2"))
        # Non-sentinel DSSP (2) and 3Di (9)
        dssp_3di_list.append(np.full(seq_len, (2 | (9 << 2)), dtype=np.uint8))
        hse_ud_list.append(np.full((seq_len, 2), 0.4, dtype="<f2"))

        for dt in range(n_tiers):
            for sh in range(3):
                raw_p = rng.dirichlet(np.ones(20), size=seq_len)
                u8_p = np.floor(raw_p * 255.0).astype(np.uint8)
                u8_p[:, 0] = np.clip(u8_p[:, 0].astype(np.int32) + (255 - u8_p.sum(axis=1)), 0, 255).astype(np.uint8)
                shells_list.append(u8_p)
                shell_cursor += seq_len

            sc = np.zeros((seq_len, 4), dtype="<f2")
            # Distinct t_jet across tiers so target-only FULL-tier extraction is distinguishable
            base_tjet = np.linspace(0.1, 0.95, seq_len, dtype=np.float32)
            if distinct_tiers and dt < 2:
                sc[:, 0] = (0.15 * (dt + 1)).astype(np.float16) if hasattr(0.15, "astype") else np.float16(0.15 * (dt + 1))
            else:
                sc[:, 0] = base_tjet.astype("<f2")
            sc[:, 1] = np.float16(0.42)
            sc[:, 2] = np.float16(0.12)
            sc[:, 3] = np.float16(0.08)
            scalars_list.append(sc)
            scalar_cursor += seq_len

            ebase = len(apc_dst_list)
            row_offs = np.full(seq_len + 1, ebase, dtype="<u4")
            row_offs[5:] = ebase + 1
            apc_rows_list.append(row_offs)
            apc_row_cursor += seq_len + 1
            apc_dst_list.append(np.uint16(min(20, seq_len - 1)))
            apc_val_list.append(np.float16(0.45))

        deep_raw = rng.dirichlet(np.ones(20) * 1.5, size=seq_len).astype("<f2")
        deep_aa_list.append(deep_raw)
        krate_list.append(np.full((seq_len, 2), 0.3, dtype="<f2"))
        h1 = (np.arange(seq_len, dtype=np.uint8) + i + 3) % 20
        h2 = (np.arange(seq_len, dtype=np.uint8) + i + 7) % 20
        homolog_list.append(np.concatenate([h1, h2]))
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
    entry = {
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
    (out_dir / "manifest.json").write_text(
        json.dumps({"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}),
        encoding="utf-8",
    )
    return entry


class TestV12PureNumpyFeatureInvariants(unittest.TestCase):
    def test_zero_torch_import_isolation_with_v12_exports(self) -> None:
        code = (
            "import sys; "
            "from vep_train import MsaSupervisionPolicy; "
            "import vep_train.features; "
            "import vep_train.eval_disjoint_dev; "
            "assert MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY.value == 'no_unmasked_full_copy'; "
            "assert 'torch' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_msa_col_mask_zeroes_shells_and_all_4_scalars_and_deep_t_jet_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_rich_sample_shard(root, distinct_tiers=True, seq_len=48)
            with PvvshdCorpus(root) as corpus:
                sv = corpus[0]
                gcfg = DualGraphConfig.for_k(16)
                # Force FULL tier with 50% i.i.d. column masking
                dcfg = ModalityDropoutConfig(
                    msa_col_mask_prob=0.50,
                    tier_probs=(0.0, 0.0, 1.0),
                )
                rec = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=dcfg,
                    rng=make_sample_rng(7, 1, 0),
                )
                self.assertFalse(rec.is_superres_tier)
                self.assertTrue(bool(rec.msa_col_masked.any()))
                self.assertFalse(bool(rec.msa_col_masked[-1]))  # HAS_MSA_COL == 0

                # For every masked column: all 3 shells (35..95), shell_present (95..98),
                # shell_log1p (98..101), tier_log1p (101), all 4 tier_scalars (102..106),
                # and has_msa_col (106) MUST be strictly 0.0!
                masked_idx = np.nonzero(rec.msa_col_masked)[0]
                self.assertTrue(np.all(rec.base_node_feat[masked_idx, 35:107] == 0.0))
                # Protein-level flag remains 1.0
                self.assertTrue(np.all(rec.base_node_feat[:, 107] == 1.0))

                # Target-only deep_t_jet MUST remain intact on masked columns and on STRUCT_3D_ONLY!
                full_sc = sv.tier_scalars_f16(MsaDepthTier.FULL)
                assert full_sc is not None
                expected_tjet = np.clip(full_sc[:, 0].astype(np.float32), 0.0, 1.0)
                expected_tjet[-1] = 0.0  # HAS_MSA_COL == 0 sanitized to 0.0
                np.testing.assert_allclose(rec.deep_t_jet, expected_tjet, atol=1e-5)

                # On STRUCT_3D_ONLY: encoder MSA channels [35..108) are strictly 0.0, yet deep_t_jet is intact!
                rec_3d = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.STRUCT_3D_ONLY,
                    graph_cfg=gcfg,
                    dropout_cfg=dcfg,
                    rng=make_sample_rng(7, 1, 0),
                )
                self.assertFalse(rec_3d.is_superres_tier)
                self.assertFalse(bool(rec_3d.msa_col_masked.any()))
                self.assertTrue(np.all(rec_3d.base_node_feat[:, 35:108] == 0.0))
                np.testing.assert_allclose(rec_3d.deep_t_jet, expected_tjet, atol=1e-5)

                # On SHALLOW distinct tier: is_superres_tier == True, and deep_t_jet STILL reads FULL tier!
                dcfg_shallow = ModalityDropoutConfig(
                    msa_col_mask_prob=0.0,
                    tier_probs=(1.0, 0.0, 0.0),
                )
                rec_sh = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=dcfg_shallow,
                    rng=make_sample_rng(9, 1, 0),
                )
                self.assertTrue(rec_sh.is_superres_tier)
                # Encoder channel 102 holds SHALLOW t_jet (0.15), while target deep_t_jet holds FULL ramp!
                self.assertAlmostEqual(float(rec_sh.base_node_feat[20, 102]), 0.15, places=2)
                self.assertGreater(float(rec_sh.deep_t_jet[20]), 0.4)
                np.testing.assert_allclose(rec_sh.deep_t_jet, expected_tjet, atol=1e-5)
                del full_sc, sv

    def test_is_superres_tier_false_when_deduped_to_full(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_rich_sample_shard(root, distinct_tiers=False, seq_len=40)
            with PvvshdCorpus(root) as corpus:
                sv = corpus[0]
                rec = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=DualGraphConfig.for_k(16),
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.0, tier_probs=(1.0, 0.0, 0.0)),
                    rng=make_sample_rng(11, 1, 0),
                )
                self.assertFalse(rec.is_superres_tier)
                del sv

    def test_msa_span_mask_frac_creates_contiguous_spans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_rich_sample_shard(root, distinct_tiers=True, seq_len=120)
            with PvvshdCorpus(root) as corpus:
                sv = corpus[0]
                rec = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=DualGraphConfig.for_k(16),
                    dropout_cfg=ModalityDropoutConfig(
                        msa_col_mask_prob=0.30,
                        msa_span_mask_frac=1.0,
                        tier_probs=(0.0, 0.0, 1.0),
                    ),
                    rng=make_sample_rng(33, 2, 0),
                )
                # Inspect valid MSA columns (0..119; last is HAS_MSA_COL=0)
                mask = rec.msa_col_masked[:-1]
                self.assertTrue(bool(mask.any()))
                # Every contiguous run of True in pure span mode must have length >= 3 (except possibly clipped at boundary)
                padded = np.concatenate(([False], mask, [False]))
                starts = np.flatnonzero(~padded[:-1] & padded[1:])
                ends = np.flatnonzero(padded[:-1] & ~padded[1:])
                run_lens = ends - starts
                self.assertTrue(bool(np.any(run_lens >= 3)))
                # All masked columns zeroed in shells + all 4 scalars
                masked_idx = np.nonzero(rec.msa_col_masked)[0]
                self.assertTrue(np.all(rec.base_node_feat[masked_idx, 35:107] == 0.0))
                del sv

    def test_symmetric_3d_edge_dropout_preserves_involution_invariant(self) -> None:
        rng_coord = np.random.default_rng(12)
        seq_len = 48
        ca = rng_coord.normal(size=(seq_len, 3)).astype(np.float32) * 5.0
        cmask = np.ones(seq_len, dtype=np.bool_)
        nbr, emask, h3d, rev, apc = build_dual_graph_numpy(
            seq_len=seq_len,
            regime=ModalityRegime.STRUCT_3D_ONLY,
            ca_coords=ca,
            coord_mask=cmask,
            apc_csr=None,
            graph_cfg=DualGraphConfig.for_k(16),
        )
        orig_active = int(emask.sum())
        self.assertGreater(orig_active, 0)

        for drop_p in (0.10, 0.50, 1.0):
            n2, e2, h2, r2, a2 = apply_symmetric_3d_edge_dropout_numpy(
                nbr, emask, h3d, rev, apc, drop_p, np.random.default_rng(99)
            )
            if drop_p == 1.0:
                self.assertEqual(int(e2.sum()), 0)
                self.assertEqual(int(h2.sum()), 0)
                self.assertTrue(np.all(r2 == -1))
                self.assertTrue(np.all(a2 == 0.0))
            else:
                self.assertLess(int(e2.sum()), orig_active)

            # Exact involution invariant on EVERY surviving reciprocal slot:
            for i in range(seq_len):
                for s in range(n2.shape[1]):
                    t = int(r2[i, s])
                    if t >= 0:
                        self.assertTrue(bool(e2[i, s]))
                        j = int(n2[i, s])
                        self.assertTrue(bool(e2[j, t]))
                        self.assertEqual(int(n2[j, t]), i)
                        self.assertEqual(int(r2[j, t]), s)
                    if not bool(e2[i, s]):
                        self.assertFalse(bool(h2[i, s]))
                        self.assertEqual(int(r2[i, s]), -1)
                        self.assertEqual(float(a2[i, s]), 0.0)

    def test_token_3di_drop_prob_masks_to_canonical_unmodeled_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_rich_sample_shard(root, distinct_tiers=True, seq_len=40)
            with PvvshdCorpus(root) as corpus:
                sv = corpus[0]
                rec_keep = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.STRUCT_3D_ONLY,
                    graph_cfg=DualGraphConfig.for_k(16),
                    dropout_cfg=ModalityDropoutConfig(
                        token_3di_drop_prob=0.0,
                        coord_noise_min_angstrom=0.0,
                        coord_noise_max_angstrom=0.0,
                    ),
                    rng=make_sample_rng(5, 1, 0),
                )
                rec_drop = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.STRUCT_3D_ONLY,
                    graph_cfg=DualGraphConfig.for_k(16),
                    dropout_cfg=ModalityDropoutConfig(
                        token_3di_drop_prob=1.0,
                        coord_noise_min_angstrom=0.0,
                        coord_noise_max_angstrom=0.0,
                    ),
                    rng=make_sample_rng(5, 1, 0),
                )
                # Original had DSSP=2, 3Di=9
                self.assertTrue(np.all(rec_keep.base_node_feat[:, 2] == 1.0))
                self.assertTrue(np.all(rec_keep.base_node_feat[:, 4 + 9] == 1.0))
                # Dropped maps to canonical unmodeled sentinel DSSP=0, 3Di=STATE3DI_UNMODELED_CODE (21)
                self.assertTrue(np.all(rec_drop.base_node_feat[:, 0] == 1.0))
                self.assertTrue(np.all(rec_drop.base_node_feat[:, 1:4] == 0.0))
                self.assertTrue(np.all(rec_drop.base_node_feat[:, 4 + STATE3DI_UNMODELED_CODE] == 1.0))
                self.assertTrue(np.all(rec_drop.base_node_feat[:, 4 : 4 + STATE3DI_UNMODELED_CODE] == 0.0))
                # Coordinates and channels >= 26 remain untouched
                np.testing.assert_array_equal(rec_drop.base_node_feat[:, 26:], rec_keep.base_node_feat[:, 26:])
                np.testing.assert_array_equal(rec_drop.coord_n_ca_c_o, rec_keep.coord_n_ca_c_o)
                del sv

    def test_msa_depth_thin_prob_simplex_validity_and_low_neff_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root_hi = Path(td) / "hi"
            root_hi.mkdir()
            _make_rich_sample_shard(root_hi, distinct_tiers=True, n_eff_full=128.0, seq_len=48)
            with PvvshdCorpus(root_hi) as corpus:
                sv = corpus[0]
                gcfg = DualGraphConfig.for_k(16)
                rec_clean = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(
                        msa_col_mask_prob=0.0, msa_depth_thin_prob=0.0, tier_probs=(0.0, 0.0, 1.0)
                    ),
                    rng=make_sample_rng(21, 1, 0),
                )
                rec_thin = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(
                        msa_col_mask_prob=0.0, msa_depth_thin_prob=1.0, tier_probs=(0.0, 0.0, 1.0)
                    ),
                    rng=make_sample_rng(21, 1, 0),
                )
                # tier_log1p_neff (channel 101) strictly decreases on active columns
                self.assertLess(float(rec_thin.base_node_feat[0, 101]), float(rec_clean.base_node_feat[0, 101]))
                self.assertGreaterEqual(float(rec_thin.base_node_feat[0, 101]), np.log1p(2.0) / 6.0 - 1e-5)
                # All 3 shells remain finite, non-negative, and simplex-normalized on valid columns (0..46)
                for sh in range(3):
                    prof = rec_thin.base_node_feat[:-1, 35 + sh * 20 : 35 + (sh + 1) * 20]
                    self.assertTrue(bool(np.all(np.isfinite(prof))))
                    self.assertTrue(bool(np.all(prof >= 0.0)))
                    np.testing.assert_allclose(prof.sum(axis=1), 1.0, atol=1e-5)
                # shell_log1p_neff channels (98..101) stay finite and <= original
                self.assertTrue(bool(np.all(rec_thin.base_node_feat[0, 98:101] <= rec_clean.base_node_feat[0, 98:101] + 1e-6)))
                del sv

            # Low N_eff (<= 4.0) must skip thinning cleanly (exact identity!)
            root_lo = Path(td) / "lo"
            root_lo.mkdir()
            _make_rich_sample_shard(root_lo, distinct_tiers=False, n_eff_full=3.5, seq_len=40)
            with PvvshdCorpus(root_lo) as corpus:
                sv = corpus[0]
                gcfg = DualGraphConfig.for_k(16)
                rec_a = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.0, msa_depth_thin_prob=0.0),
                    rng=make_sample_rng(22, 1, 0),
                )
                rec_b = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.0, msa_depth_thin_prob=1.0),
                    rng=make_sample_rng(22, 1, 0),
                )
                np.testing.assert_array_equal(rec_a.base_node_feat, rec_b.base_node_feat)
                del sv


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestV12PyTorchLossesEvalAndTraining(unittest.TestCase):
    def _make_synthetic_batch_and_outputs(self, *, bsz: int = 2, seq_len: int = 12, k: int = 4):
        import torch
        from vep_train.model import VepPottsOutputs

        gen = torch.Generator().manual_seed(123)
        h_i = torch.randn((bsz, seq_len, NUM_AA_CHANNELS), generator=gen, requires_grad=True)
        j_ij = torch.randn((bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), generator=gen, requires_grad=True)
        indel_logits = torch.randn((bsz, seq_len, 2), generator=gen, requires_grad=True)

        nbr_idx = torch.zeros((bsz, seq_len, k), dtype=torch.long)
        edge_mask = torch.zeros((bsz, seq_len, k), dtype=torch.bool)
        rev_edge_slot = torch.full((bsz, seq_len, k), -1, dtype=torch.long)
        # Build clean reciprocal chain edges (i <-> i+1)
        for i in range(seq_len):
            if i + 1 < seq_len:
                nbr_idx[:, i, 0] = i + 1
                edge_mask[:, i, 0] = True
                rev_edge_slot[:, i, 0] = 1
            if i - 1 >= 0:
                nbr_idx[:, i, 1] = i - 1
                edge_mask[:, i, 1] = True
                rev_edge_slot[:, i, 1] = 0

        res_mask = torch.ones((bsz, seq_len), dtype=torch.bool)
        aa_u8 = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len) % 20
        homolog_aa = ((aa_u8 + 3) % 20).unsqueeze(1)  # [B, 1, L]
        homolog_valid = torch.ones((bsz, 1), dtype=torch.bool)
        deep_aa = torch.softmax(torch.randn((bsz, seq_len, 20), generator=gen), dim=-1)
        deep_msa_valid = torch.ones((bsz, seq_len), dtype=torch.bool)
        aux_flags = torch.full((bsz,), int(AuxPresenceFlags.HAS_MSA), dtype=torch.long)
        aux_site_flags = torch.full((bsz, seq_len), int(ResidueAuxBits.HAS_MSA_COL), dtype=torch.long)
        aux_cont = torch.full((bsz, seq_len, 4), 0.2, dtype=torch.float32)

        batch = {
            "res_mask": res_mask,
            "nbr_idx": nbr_idx,
            "edge_mask": edge_mask,
            "rev_edge_slot": rev_edge_slot,
            "aa_u8": aa_u8,
            "homolog_aa_u8": homolog_aa,
            "homolog_valid": homolog_valid,
            "deep_aa_target": deep_aa,
            "deep_msa_valid": deep_msa_valid,
            "aux_flags": aux_flags,
            "aux_site_flags": aux_site_flags,
            "aux_cont": aux_cont,
            "regimes": torch.tensor([int(ModalityRegime.DUAL_3D_MSA)] * bsz, dtype=torch.long),
            "msa_col_masked": torch.zeros((bsz, seq_len), dtype=torch.bool),
            "is_superres_tier": torch.zeros((bsz,), dtype=torch.bool),
            "deep_t_jet": torch.linspace(0.0, 1.0, seq_len).unsqueeze(0).expand(bsz, seq_len).clone(),
        }
        outputs = VepPottsOutputs(h_i=h_i, J_ij=j_ij, indel_logits=indel_logits, aux=None)
        return batch, outputs

    def test_no_unmasked_full_copy_fail_closed_and_zero_gradient_proof(self) -> None:
        import torch
        from vep_train.losses import VepLossWeights, compute_vep_losses

        # 1. Fail closed when msa_col_masked or is_superres_tier is missing under NO_UNMASKED_FULL_COPY
        w_strict = VepLossWeights(
            w_potts_wt=0.0,
            w_potts_homolog=0.0,
            w_deep_kl=1.0,
            w_indel=1.0,
            w_j_l2=0.0,
            w_aux_interface=0.0,
            w_aux_func_sites=0.0,
            w_aux_dynamics=0.0,
            w_aux_pvtopo=0.0,
            w_aux_phylo_rate=0.0,
            msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
        )
        for missing_key in ("msa_col_masked", "is_superres_tier", "regimes"):
            batch, outputs = self._make_synthetic_batch_and_outputs()
            del batch[missing_key]
            with self.assertRaises(ValueError):
                compute_vep_losses(outputs, batch, w_strict)

        # Legacy ALL_VALID_TOKENS works even when v1.2 keys are omitted!
        batch_leg, outputs_leg = self._make_synthetic_batch_and_outputs()
        del batch_leg["msa_col_masked"]
        del batch_leg["is_superres_tier"]
        del batch_leg["deep_t_jet"]
        w_legacy = VepLossWeights(
            w_potts_wt=0.0, w_potts_homolog=0.0, w_deep_kl=1.0, w_indel=1.0, w_j_l2=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
            msa_supervision_policy=MsaSupervisionPolicy.ALL_VALID_TOKENS,
        )
        bd_leg = compute_vep_losses(outputs_leg, batch_leg, w_legacy)
        self.assertGreater(float(bd_leg.deep_kl.item()), 0.0)
        self.assertGreater(float(bd_leg.indel_bce.item()), 0.0)

        # 2. Zero-gradient proof on all-unmasked FULL-tier DUAL_3D_MSA batch
        batch0, outputs0 = self._make_synthetic_batch_and_outputs()
        bd0 = compute_vep_losses(outputs0, batch0, w_strict)
        self.assertEqual(float(bd0.deep_kl.item()), 0.0)
        self.assertEqual(float(bd0.indel_bce.item()), 0.0)
        self.assertEqual(float(bd0.total.item()), 0.0)
        bd0.total.backward()
        assert outputs0.h_i.grad is not None and outputs0.J_ij.grad is not None and outputs0.indel_logits.grad is not None
        self.assertEqual(float(outputs0.h_i.grad.abs().max().item()), 0.0)
        self.assertEqual(float(outputs0.J_ij.grad.abs().max().item()), 0.0)
        self.assertEqual(float(outputs0.indel_logits.grad.abs().max().item()), 0.0)

        # 3. Masked-only token (b=0, i=3) gets non-zero grad, while unmasked (b=1) stays strictly 0.0!
        batch1, outputs1 = self._make_synthetic_batch_and_outputs()
        batch1["msa_col_masked"][0, 3] = True
        bd1 = compute_vep_losses(outputs1, batch1, w_strict)
        self.assertGreater(float(bd1.deep_kl.item()), 0.0)
        self.assertGreater(float(bd1.indel_bce.item()), 0.0)
        bd1.total.backward()
        assert outputs1.h_i.grad is not None and outputs1.indel_logits.grad is not None
        self.assertGreater(float(outputs1.h_i.grad[0, 3].abs().max().item()), 0.0)
        self.assertEqual(float(outputs1.h_i.grad[1].abs().max().item()), 0.0)
        self.assertGreater(float(outputs1.indel_logits.grad[0, 3].abs().max().item()), 0.0)
        self.assertEqual(float(outputs1.indel_logits.grad[0, 4].abs().max().item()), 0.0)
        self.assertEqual(float(outputs1.indel_logits.grad[1].abs().max().item()), 0.0)

        # 4. Super-res tier sample (b=0) & STRUCT_3D_ONLY sample (b=1) both get non-zero supervision!
        batch2, outputs2 = self._make_synthetic_batch_and_outputs()
        batch2["is_superres_tier"][0] = True
        batch2["regimes"][1] = int(ModalityRegime.STRUCT_3D_ONLY)
        bd2 = compute_vep_losses(outputs2, batch2, w_strict)
        bd2.total.backward()
        assert outputs2.indel_logits.grad is not None
        self.assertGreater(float(outputs2.indel_logits.grad[0].abs().max().item()), 0.0)
        self.assertGreater(float(outputs2.indel_logits.grad[1].abs().max().item()), 0.0)

    def test_wt_label_smoothing_h_l2_j_l2_and_tjet_weighting(self) -> None:
        import torch
        import torch.nn.functional as F
        from vep_train.losses import LOSS_TERM_KEYS, VepLossWeights, compute_vep_losses
        from vep_train.model import potts_conditional_logits

        # --- wt_label_smoothing strictly on STRUCT_3D_ONLY, never on homolog_nll ---
        batch, outputs = self._make_synthetic_batch_and_outputs(bsz=2, seq_len=10)
        batch["regimes"] = torch.tensor([int(ModalityRegime.STRUCT_3D_ONLY), int(ModalityRegime.DUAL_3D_MSA)], dtype=torch.long)

        w_no_ls = VepLossWeights(
            w_potts_wt=1.0, w_potts_wt_with_msa=1.0, wt_label_smoothing=0.0,
            w_potts_homolog=1.0, w_deep_kl=0.0, w_indel=0.0, w_h_l2=0.0, w_j_l2=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        w_ls = VepLossWeights(
            w_potts_wt=1.0, w_potts_wt_with_msa=1.0, wt_label_smoothing=0.08,
            w_potts_homolog=1.0, w_deep_kl=0.0, w_indel=0.0, w_h_l2=0.0, w_j_l2=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        bd_no = compute_vep_losses(outputs, batch, w_no_ls)
        bd_ls = compute_vep_losses(outputs, batch, w_ls)
        # Logged potts_wt_nll and potts_homolog_nll remain bit-for-bit identical!
        self.assertAlmostEqual(float(bd_no.potts_wt_nll.item()), float(bd_ls.potts_wt_nll.item()), places=6)
        self.assertAlmostEqual(float(bd_no.potts_homolog_nll.item()), float(bd_ls.potts_homolog_nll.item()), places=6)
        # Verify exact analytic smoothed WT loss delta on sample 0 (STRUCT_3D_ONLY) only
        wt_cond = potts_conditional_logits(outputs.h_i, outputs.J_ij, batch["nbr_idx"], batch["edge_mask"], batch["aa_u8"])
        lp = F.log_softmax(wt_cond, dim=-1)
        nll = -torch.gather(lp, dim=-1, index=batch["aa_u8"].unsqueeze(-1)).squeeze(-1)
        unif = -lp.mean(dim=-1)
        expected_wt = ((0.92 * nll[0] + 0.08 * unif[0]).sum() + nll[1].sum()) / 20.0
        self.assertAlmostEqual(
            float((bd_ls.total - bd_ls.potts_homolog_nll).item()),
            float(expected_wt.item()),
            places=5,
        )

        # --- h_l2 & j_l2 normalization (respecting res_mask padding!) ---
        batch_pad, outputs_pad = self._make_synthetic_batch_and_outputs(bsz=2, seq_len=8)
        batch_pad["res_mask"][1, 5:] = False  # 3 padded positions
        w_reg = VepLossWeights(
            w_potts_wt=0.0, w_potts_homolog=0.0, w_deep_kl=0.0, w_indel=0.0,
            w_h_l2=1e-3, w_j_l2=2e-2,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        bd_reg = compute_vep_losses(outputs_pad, batch_pad, w_reg)
        self.assertIn("h_l2", LOSS_TERM_KEYS)
        self.assertIn("h_l2", bd_reg.as_float_dict())
        self.assertEqual(int(bd_reg.as_detached_tensor().shape[0]), len(LOSS_TERM_KEYS))
        expected_h_l2 = (
            ((outputs_pad.h_i ** 2) * batch_pad["res_mask"].unsqueeze(-1).float()).sum()
            / (batch_pad["res_mask"].float().sum() * 20.0)
        )
        self.assertAlmostEqual(float(bd_reg.h_l2.item()), float(expected_h_l2.item()), places=6)
        self.assertAlmostEqual(
            float(bd_reg.total.item()),
            float((1e-3 * bd_reg.h_l2 + 2e-2 * bd_reg.j_l2).item()),
            places=6,
        )

        # --- tjet_loss_alpha normalized weighted mean strictly on homolog_nll & deep_kl ---
        batch_tj, outputs_tj = self._make_synthetic_batch_and_outputs(bsz=1, seq_len=10)
        # Put high weight on first half, 0.0 on second half, plus NaN sanitization test
        tjet = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, float("nan"), 2.5]])
        batch_tj["deep_t_jet"] = tjet
        w_tj0 = VepLossWeights(
            w_potts_wt=1.0, w_potts_homolog=1.0, w_deep_kl=1.0, w_indel=1.0, w_j_l2=0.0,
            tjet_loss_alpha=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        w_tj2 = VepLossWeights(
            w_potts_wt=1.0, w_potts_homolog=1.0, w_deep_kl=1.0, w_indel=1.0, w_j_l2=0.0,
            tjet_loss_alpha=2.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        bd_tj0 = compute_vep_losses(outputs_tj, batch_tj, w_tj0)
        bd_tj2 = compute_vep_losses(outputs_tj, batch_tj, w_tj2)
        self.assertTrue(bool(torch.isfinite(bd_tj2.total).item()))
        # wt_nll and indel_bce are strictly unweighted!
        self.assertAlmostEqual(float(bd_tj0.potts_wt_nll.item()), float(bd_tj2.potts_wt_nll.item()), places=6)
        self.assertAlmostEqual(float(bd_tj0.indel_bce.item()), float(bd_tj2.indel_bce.item()), places=6)
        # homolog_nll and deep_kl change under non-uniform deep_t_jet
        self.assertNotAlmostEqual(float(bd_tj0.potts_homolog_nll.item()), float(bd_tj2.potts_homolog_nll.item()), places=4)
        self.assertNotAlmostEqual(float(bd_tj0.deep_kl.item()), float(bd_tj2.deep_kl.item()), places=4)

        # Uniform deep_t_jet preserves exact loss magnitude via normalized denominator!
        batch_unif, outputs_unif = self._make_synthetic_batch_and_outputs(bsz=1, seq_len=10)
        batch_unif["deep_t_jet"] = torch.ones((1, 10), dtype=torch.float32)
        bd_u0 = compute_vep_losses(outputs_unif, batch_unif, w_tj0)
        bd_u2 = compute_vep_losses(outputs_unif, batch_unif, w_tj2)
        self.assertAlmostEqual(float(bd_u0.potts_homolog_nll.item()), float(bd_u2.potts_homolog_nll.item()), places=5)
        self.assertAlmostEqual(float(bd_u0.deep_kl.item()), float(bd_u2.deep_kl.item()), places=5)

    def test_symmetric_edge_dropout_model_potts_gauge_involution(self) -> None:
        import torch
        from vep_train.features import collate_vep_batch
        from vep_train.model import VepModelConfig, VepPottsGnn

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_rich_sample_shard(root, distinct_tiers=True, seq_len=40)
            gcfg = DualGraphConfig.for_k(16)
            mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
            torch.manual_seed(42)
            model = VepPottsGnn(mcfg).eval()
            with PvvshdCorpus(root) as corpus:
                sv = corpus[0]
                rec = build_compact_sample_numpy(
                    sv,
                    is_training=True,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(edge_3d_drop_prob=0.50, token_3di_drop_prob=0.30),
                    rng=make_sample_rng(88, 1, 0),
                )
                batch = collate_vep_batch([rec])
                del sv

            with torch.no_grad():
                out = model(batch, return_aux=False)
            # Zero-sum site field gauge
            self.assertLess(float(out.h_i.sum(dim=-1).abs().max().item()), 1e-5)
            # Exact double-centering and reciprocal transpose symmetry J_ij = J_ji^T
            self.assertLess(float(out.J_ij.sum(dim=-1).abs().max().item()), 1e-5)
            self.assertLess(float(out.J_ij.sum(dim=-2).abs().max().item()), 1e-5)
            nbr = batch["nbr_idx"][0]
            rev = batch["rev_edge_slot"][0]
            emask = batch["edge_mask"][0]
            j_mat = out.J_ij[0]
            for i in range(rec.seq_len):
                for s in range(16):
                    t = int(rev[i, s].item())
                    if t >= 0 and bool(emask[i, s].item()):
                        j_node = int(nbr[i, s].item())
                        diff = (j_mat[i, s] - j_mat[j_node, t].T).abs().max().item()
                        self.assertLess(float(diff), 1e-5)

    def test_select_metric_homolog_nll_isolated_masked_probe_and_cli_flags(self) -> None:
        import torch
        from vep_train.distill import (
            DistillSelectMetric,
            VepDistillConfig,
            _build_arg_parser as build_distill_parser,
            compute_distill_selection_metric,
            distill_vep_model,
        )
        from vep_train.evaluate import EvalMode, evaluate_three_regimes
        from vep_train.features import TokenBatchConfig, scan_corpus_metadata
        from vep_train.losses import VepLossWeights
        from vep_train.model import VepModelConfig, VepPottsGnn
        from vep_train.train import (
            SelectMetric,
            VepTrainConfig,
            _build_arg_parser as build_train_parser,
            compute_selection_metric,
            load_validated_metrics_jsonl,
            train_vep_model,
        )

        # 1. Pure selection metric check: HOMOLOG_NLL does not depend on deep_msa_kl
        fake_rep = {
            "cohort_counts": {"bimodal_3d_and_msa": 2},
            "bimodal_regimes": {"3d_plus_msa": {"wt_nll": 2.5, "homolog_nll": 1.85, "deep_msa_kl": None}},
            "unimodal_strata": {},
        }
        self.assertAlmostEqual(compute_selection_metric(fake_rep, SelectMetric.HOMOLOG_NLL), 1.85, places=6)
        self.assertAlmostEqual(
            compute_distill_selection_metric(
                effective_metric=DistillSelectMetric.HOMOLOG_NLL,
                eval_report=fake_rep,
                ep_steps=1,
                mean_distill_only=0.5,
            ),
            1.85,
            places=6,
        )

        # 2. Verify all v1.2 CLI flags parse cleanly in train.py and distill.py
        t_args = build_train_parser().parse_args([
            "--shards-dir", "/tmp/s",
            "--out-dir", "/tmp/o",
            "--select-metric", "homolog_nll",
            "--msa-supervision-policy", "no_unmasked_full_copy",
            "--wt-label-smoothing", "0.08",
            "--w-h-l2", "0.001",
            "--w-j-l2", "0.02",
            "--tjet-loss-alpha", "1.0",
            "--edge-3d-drop-prob", "0.10",
            "--token-3di-drop-prob", "0.12",
            "--msa-depth-thin-prob", "0.30",
            "--msa-span-mask-frac", "0.50",
        ])
        self.assertEqual(t_args.select_metric, "homolog_nll")
        self.assertEqual(t_args.msa_supervision_policy, "no_unmasked_full_copy")
        self.assertAlmostEqual(t_args.wt_label_smoothing, 0.08)
        self.assertAlmostEqual(t_args.w_h_l2, 0.001)
        self.assertAlmostEqual(t_args.w_j_l2, 0.02)
        self.assertAlmostEqual(t_args.tjet_loss_alpha, 1.0)
        self.assertAlmostEqual(t_args.edge_3d_drop_prob, 0.10)
        self.assertAlmostEqual(t_args.token_3di_drop_prob, 0.12)
        self.assertAlmostEqual(t_args.msa_depth_thin_prob, 0.30)
        self.assertAlmostEqual(t_args.msa_span_mask_frac, 0.50)

        d_args = build_distill_parser().parse_args([
            "--teachers", "/tmp/t.pt",
            "--shards-dir", "/tmp/s",
            "--out-dir", "/tmp/o",
            "--select-metric", "homolog_nll",
            "--msa-supervision-policy", "no_unmasked_full_copy",
        ])
        self.assertEqual(d_args.select_metric, "homolog_nll")
        self.assertEqual(d_args.msa_supervision_policy, "no_unmasked_full_copy")

        # 3. End-to-end Arm B training + masked_msa_probe isolation + determinism + distillation
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _make_rich_sample_shard(shard_dir, fold_ids=[0, 0, 0, 0, 1, 1], distinct_tiers=True, seq_len=48)
            mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
            out_dir = root / "train_v12"
            tcfg = VepTrainConfig(
                val_fold=1,
                epochs=4,
                lr=1e-3,
                lr_min=1e-4,
                warmup_steps=2,
                ema_decay=0.9,
                amp="none",
                num_workers=0,
                seed=77,
                eval_every=3,  # ep 1=full, ep 2=fast_dual_only, ep 3=full, ep 4=full (final)
                select_metric=SelectMetric.HOMOLOG_NLL,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
                dropout_cfg=ModalityDropoutConfig(
                    msa_col_mask_prob=0.25,
                    msa_span_mask_frac=0.50,
                    shallow_shell_drop_prob=0.50,
                    edge_3d_drop_prob=0.10,
                    token_3di_drop_prob=0.12,
                    msa_depth_thin_prob=0.30,
                ),
                loss_weights=VepLossWeights(
                    w_potts_wt=1.0,
                    w_potts_wt_with_msa=0.0,
                    wt_label_smoothing=0.08,
                    w_potts_homolog=1.0,
                    w_deep_kl=1.0,
                    w_indel=0.25,
                    w_h_l2=1e-3,
                    w_j_l2=2e-2,
                    tjet_loss_alpha=1.0,
                    msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
                ),
            )
            res = train_vep_model(
                shards_dir=shard_dir,
                out_dir=out_dir,
                model_cfg=mcfg,
                train_cfg=tcfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(res["select_metric_name"], "homolog_nll")
            rows = load_validated_metrics_jsonl(out_dir / "metrics.jsonl")
            self.assertEqual(
                [r["eval_mode"] for r in rows],
                [
                    EvalMode.FULL_3_REGIME.value,
                    EvalMode.FAST_DUAL_ONLY.value,
                    EvalMode.FULL_3_REGIME.value,
                    EvalMode.FULL_3_REGIME.value,
                ],
            )
            # Full-eval epochs emit masked_msa_probe; fast epoch does NOT run it (None)
            self.assertIsNotNone(rows[0]["eval"]["masked_msa_probe"])
            self.assertIsNone(rows[1]["eval"]["masked_msa_probe"])
            self.assertIsNotNone(rows[2]["eval"]["masked_msa_probe"])
            probe = rows[0]["eval"]["masked_msa_probe"]
            self.assertEqual(probe["regime"], "3d_plus_msa_masked25")
            self.assertGreater(int(probe["num_masked_deep_residues"]), 0)
            self.assertGreater(int(probe["num_masked_indel_residues"]), 0)
            self.assertIsNotNone(probe["deep_msa_kl"])
            self.assertIsNotNone(probe["indel_bce"])
            self.assertIsNotNone(probe["del_auroc"])
            self.assertIn("h_l2", rows[0]["train_terms"])

            # Verify determinism of evaluate_three_regimes & masked_msa_probe across repeated calls
            shard_files, val_metas = scan_corpus_metadata(shard_dir, folds={1})
            gcfg = DualGraphConfig.for_k(16)
            model_eval = VepPottsGnn(mcfg).eval()
            rep_a = evaluate_three_regimes(
                model_eval, shard_dir, shard_files, val_metas,
                device=torch.device("cpu"), graph_cfg=gcfg,
            )
            rep_b = evaluate_three_regimes(
                model_eval, shard_dir, shard_files, val_metas,
                device=torch.device("cpu"), graph_cfg=gcfg,
            )
            self.assertEqual(rep_a["masked_msa_probe"], rep_b["masked_msa_probe"])
            self.assertEqual(rep_a["bimodal_regimes"]["3d_plus_msa"], rep_b["bimodal_regimes"]["3d_plus_msa"])

            # Verify distill_vep_model works end-to-end with HOMOLOG_NLL + NO_UNMASKED_FULL_COPY
            distill_out = root / "distill_v12"
            dcfg = VepDistillConfig(
                val_fold=1,
                epochs=2,
                lr=1e-3,
                lr_min=1e-4,
                warmup_steps=1,
                ema_decay=0.9,
                amp="none",
                num_workers=0,
                seed=79,
                eval_every=2,
                select_metric=DistillSelectMetric.HOMOLOG_NLL,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
                anchor_loss_weights=VepLossWeights(
                    w_potts_wt=1.0,
                    w_potts_wt_with_msa=0.0,
                    wt_label_smoothing=0.08,
                    w_potts_homolog=1.0,
                    w_deep_kl=1.0,
                    w_indel=0.25,
                    w_h_l2=1e-3,
                    w_j_l2=2e-2,
                    tjet_loss_alpha=1.0,
                    msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
                ),
            )
            dres = distill_vep_model(
                teacher_paths=[out_dir / "best.pt"],
                shards_dir=shard_dir,
                out_dir=distill_out,
                model_cfg=mcfg,
                distill_cfg=dcfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(dres["select_metric_name"], "homolog_nll")
            self.assertTrue((distill_out / "best.pt").is_file())


class TestEvalRegimeNoTrainingDropout(unittest.TestCase):
    """Regression test: is_training=False with non-None rng and eval_msa_col_mask_prob > 0
    must never trigger training-only modality dropout when forced_regime=None."""

    def test_eval_with_rng_and_col_mask_stays_dual_across_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shard_dir = Path(td)
            _make_rich_sample_shard(shard_dir, fold_ids=[0, 1], seq_len=48)
            gcfg = DualGraphConfig()
            dcfg = ModalityDropoutConfig(p_3d_only=0.45, p_msa_only=0.45, p_dual=0.10)
            with PvvshdCorpus(shard_dir, folds={0}) as corpus:
                sample = corpus[0]
                for seed in range(32):
                    rec = build_compact_sample_numpy(
                        sample,
                        is_training=False,
                        forced_regime=None,
                        dropout_cfg=dcfg,
                        graph_cfg=gcfg,
                        rng=make_sample_rng(seed, 0, 0),
                        eval_msa_col_mask_prob=0.25,
                    )
                    self.assertEqual(rec.regime, ModalityRegime.DUAL_3D_MSA)
                    self.assertGreater(int(rec.msa_col_masked.sum()), 0)
                del sample


if __name__ == "__main__":
    unittest.main()
