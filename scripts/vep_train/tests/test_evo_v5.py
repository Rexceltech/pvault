# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit and parity tests for `PVVEP07` `EvoTowerV5` Option 1A (`RM-186`) & 4D WT-free `GaussDCA` edge scalars."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from vep_train.constants import (
    NUM_AA_CHANNELS,
    PVVEP07_DEFAULT_J_LOW_RANK,
    PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP07_EVO_DEFAULT_NUM_LAYERS,
    PVVEP07_HEADER_BYTES,
    PVVEP07_MAGIC,
    PVVEP07_VERSION,
    compute_pvvep07_evo_edge_in_dim,
    dequantize_gauss_dca_j_pair,
)
from vep_train.evo_v5 import (
    EVO_V5_EDGE_IN_DIM,
    EVO_V5_MODEL_ARCH,
    EVO_V5_NODE_IN_DIM,
    EvoTowerV5,
    EvoTowerV5Config,
    build_evo_v5_gauss_dca_edge_stats_numpy,
    build_synthetic_evo_v5_sample,
    collate_evo_v5_batch,
    collate_evo_v5_packed,
    compute_evo_v5_edge_features_numpy,
    compute_evo_v5_edge_features_packed_torch,
    compute_evo_v5_edge_features_torch,
    compute_gauss_dca_j_edge_stats_batch_numpy,
    compute_gauss_dca_j_edge_stats_single_numpy,
)
from vep_train.export_pvvep import (
    MmapPvvep07Model,
    Pvvep07Header,
    export_pvvep07_binary,
    numpy_infer_pvvep07_evo,
)
from vep_train.model_v2 import (
    STRUCT3D_V3_MODEL_ARCH,
    Struct3dTowerV3,
    Struct3dTowerV3Config,
)


class TestEvoTowerV5Option1A(unittest.TestCase):
    def test_option_1a_config_and_exact_pvvep07_byte_strides(self) -> None:
        cfg = EvoTowerV5Config()
        self.assertEqual(cfg.num_layers, PVVEP07_EVO_DEFAULT_NUM_LAYERS)
        self.assertEqual(cfg.num_layers, 4)
        self.assertEqual(cfg.hidden_dim, 128)
        self.assertEqual(cfg.msg_dim, 256)
        self.assertEqual(cfg.ffn_dim, 512)
        self.assertEqual(cfg.j_head_hidden, 256)
        self.assertEqual(cfg.global_ctx_bottleneck, 16)
        self.assertEqual(cfg.k_neighbors, PVVEP07_EVO_DEFAULT_K_NEIGHBORS)
        self.assertEqual(cfg.k_neighbors, 24)
        self.assertEqual(cfg.j_low_rank, PVVEP07_DEFAULT_J_LOW_RANK)
        self.assertEqual(cfg.j_low_rank, 16)
        self.assertEqual(cfg.hopfield_rank, 8)
        self.assertEqual(cfg.node_in_dim, EVO_V5_NODE_IN_DIM)
        self.assertEqual(cfg.node_in_dim, 238)
        self.assertEqual(cfg.edge_in_dim, EVO_V5_EDGE_IN_DIM)
        self.assertEqual(cfg.edge_in_dim, 75)
        self.assertEqual(compute_pvvep07_evo_edge_in_dim(32), 75)
        self.assertEqual(cfg.to_dict()["model_arch"], EVO_V5_MODEL_ARCH)
        self.assertEqual(EvoTowerV5Config.from_dict(cfg.to_dict()), cfg)

        # Verify exact 64B-aligned PVVEP07 strides for Struct3dTowerV3 (4L) + EvoTowerV5-1A (4L, r=16)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            torch.manual_seed(7001)
            s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(128, num_layers=4, dropout=0.0)
            s3d_ckpt = tmp / "s3d_v3.pt"
            torch.save(
                {
                    "model_arch": STRUCT3D_V3_MODEL_ARCH,
                    "model_config": s3d_cfg.to_dict(),
                    "model_state_dict": Struct3dTowerV3(s3d_cfg).state_dict(),
                },
                s3d_ckpt,
            )
            for use_gdca, exp_evo_stride in ((False, 8_716_992), (True, 8_717_824)):
                evo_cfg = EvoTowerV5Config.for_hidden_dim(
                    128,
                    num_layers=4,
                    k_neighbors=24,
                    j_low_rank=16,
                    hopfield_rank=8,
                    use_gauss_dca_skip=use_gdca,
                    dropout=0.0,
                )
                evo_ckpt = tmp / f"evo_v5_{int(use_gdca)}.pt"
                torch.save(
                    {
                        "model_arch": EVO_V5_MODEL_ARCH,
                        "model_config": evo_cfg.to_dict(),
                        "model_state_dict": EvoTowerV5(evo_cfg).state_dict(),
                    },
                    evo_ckpt,
                )
                out_bin = tmp / f"pvvep07_1a_{int(use_gdca)}.pvvep"
                meta = export_pvvep07_binary(
                    struct3d_checkpoints=[s3d_ckpt],
                    evo_checkpoints=[evo_ckpt],
                    out_path=out_bin,
                    default_indel_mode="unified_mdi",
                    parity_tol=5.0e-5,
                )
                self.assertEqual(meta["format"], "PVVEP07")
                self.assertEqual(meta["version"], PVVEP07_VERSION)
                self.assertEqual(meta["s3d_member_stride_bytes"], 8_904_896)
                self.assertEqual(meta["evo_member_stride_bytes"], exp_evo_stride)
                self.assertEqual(meta["file_bytes"], PVVEP07_HEADER_BYTES + 8_904_896 + exp_evo_stride)
                self.assertLess(meta["parity"]["evo_v5"]["max_abs_delta_e_diff"], 1.0e-5)
                self.assertLess(meta["parity"]["struct3d"]["max_abs_h_diff"], 1.0e-5)

                # Retired PVVEP05 magic fails closed in Pvvep07Header.unpack_and_validate
                raw = bytearray(out_bin.read_bytes()[:PVVEP07_HEADER_BYTES])
                self.assertEqual(bytes(raw[:8]), PVVEP07_MAGIC)
                raw[:8] = b"PVVEP05\x00"
                with self.assertRaisesRegex(ValueError, "Invalid PVVEP07 magic"):
                    Pvvep07Header.unpack_and_validate(bytes(raw))

    def test_4d_gauss_dca_edge_stats_invariants_and_anticopy_masking(self) -> None:
        rng = np.random.default_rng(7002)
        j_mat = rng.normal(0.0, 0.35, size=(NUM_AA_CHANNELS, NUM_AA_CHANNELS)).astype(np.float32)
        j_mat -= j_mat.mean(axis=-1, keepdims=True)
        j_mat -= j_mat.mean(axis=-2, keepdims=True)

        st = compute_gauss_dca_j_edge_stats_single_numpy(j_mat)
        self.assertEqual(st.shape, (4,))
        self.assertEqual(st.dtype, np.float32)
        self.assertEqual(float(st[0]), 1.0)
        self.assertGreater(float(st[1]), 0.0)
        self.assertLessEqual(float(st[1]), 4.0)
        self.assertGreater(float(st[2]), 0.0)
        self.assertLessEqual(float(st[2]), 1.0)
        self.assertGreater(float(st[3]), 0.0)
        self.assertLessEqual(float(st[3]), 1.0)

        # Transpose invariance: f(J^T) == f(J) bit-for-bit
        st_t = compute_gauss_dca_j_edge_stats_single_numpy(j_mat.T)
        np.testing.assert_allclose(st, st_t, atol=1.0e-7, rtol=0.0)

        # AA-permutation invariance (strictly WT-free!)
        perm_r = rng.permutation(NUM_AA_CHANNELS)
        perm_c = rng.permutation(NUM_AA_CHANNELS)
        st_perm = compute_gauss_dca_j_edge_stats_single_numpy(j_mat[np.ix_(perm_r, perm_c)])
        np.testing.assert_allclose(st, st_perm, atol=1.0e-7, rtol=0.0)

        # Zero block: F == 0 -> exact [1.0, 0.0, 0.0, 0.0] with zero 0/0 NaN
        st_zero = compute_gauss_dca_j_edge_stats_single_numpy(np.zeros((20, 20), dtype=np.float32))
        np.testing.assert_array_equal(st_zero, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        # Batch vs single exact match
        batch_st = compute_gauss_dca_j_edge_stats_batch_numpy(np.stack([j_mat, np.zeros((20, 20), dtype=np.float32)]))
        np.testing.assert_allclose(batch_st[0], st, atol=1.0e-7)
        np.testing.assert_array_equal(batch_st[1], st_zero)

        # Single-pass builder: active on BOTH Arm A and Arm B, non-reciprocal edges, and anti-copy masked cols!
        seq_len, k = 10, 3
        nbr_idx = np.array(
            [
                [1, 7, 8],  # 0 -> 7 (reciprocal), 0 -> 8 (non-reciprocal)
                [0, 2, 9],
                [1, 3, 0],
                [2, 4, 0],
                [3, 5, 0],
                [4, 6, 0],
                [5, 7, 0],
                [6, 0, 8],  # 7 -> 0 (reciprocal with 0 -> 7)
                [7, 9, 1],  # 8 does NOT point back to 0!
                [8, 1, 2],
            ],
            dtype=np.int32,
        )
        edge_mask = np.ones((seq_len, k), dtype=np.bool_)
        col_active = np.ones((seq_len,), dtype=np.bool_)
        col_active[9] = False  # Masked column -> edge (1, 9) MUST stay exact zero!

        gdca_dtype = np.dtype(
            [
                ("src", "<u2"),
                ("dst", "<u2"),
                ("scale_f16", "<f2"),
                ("_pad", "<u2"),
                ("j_i8", "<i1", (400,)),
            ]
        )
        jpairs = np.zeros(3, dtype=gdca_dtype)
        # Pair 0: (0, 7) reciprocal, both active
        jpairs[0]["src"] = 0
        jpairs[0]["dst"] = 7
        jpairs[0]["scale_f16"] = np.float16(1.25)
        jpairs[0]["j_i8"] = rng.integers(-100, 101, size=400, dtype=np.int8)
        # Pair 1: (0, 8) non-reciprocal (only 0 -> 8 in graph), both active
        jpairs[1]["src"] = 0
        jpairs[1]["dst"] = 8
        jpairs[1]["scale_f16"] = np.float16(0.75)
        jpairs[1]["j_i8"] = rng.integers(-80, 81, size=400, dtype=np.int8)
        # Pair 2: (1, 9) endpoint 9 masked -> MUST be zeroed!
        jpairs[2]["src"] = 1
        jpairs[2]["dst"] = 9
        jpairs[2]["scale_f16"] = np.float16(2.0)
        jpairs[2]["j_i8"] = rng.integers(-120, 121, size=400, dtype=np.int8)

        # Arm A (collect_arm_b_pairs=False) still populates 4D edge stats!
        st_a, u_a, v_a, _, _, j_a = build_evo_v5_gauss_dca_edge_stats_numpy(
            seq_len=seq_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            col_active=col_active,
            gauss_dca_j_pairs=jpairs,
            gdca_active=True,
            collect_arm_b_pairs=False,
        )
        self.assertEqual(len(u_a), 0)
        self.assertEqual(len(v_a), 0)
        self.assertEqual(j_a.shape, (0, 20, 20))
        # (0, 7) reciprocal gets identical stats on both 0->7 (slot 1) and 7->0 (slot 1)
        j07 = dequantize_gauss_dca_j_pair(jpairs[0]["j_i8"], jpairs[0]["scale_f16"])
        exp07 = compute_gauss_dca_j_edge_stats_single_numpy(j07)
        np.testing.assert_allclose(st_a[0, 1], exp07, atol=1.0e-7)
        np.testing.assert_allclose(st_a[7, 1], exp07, atol=1.0e-7)
        # (0, 8) non-reciprocal gets stats on 0->8 (slot 2)
        j08 = dequantize_gauss_dca_j_pair(jpairs[1]["j_i8"], jpairs[1]["scale_f16"])
        exp08 = compute_gauss_dca_j_edge_stats_single_numpy(j08)
        np.testing.assert_allclose(st_a[0, 2], exp08, atol=1.0e-7)
        # (1, 9) masked endpoint 9 stays strictly zero
        np.testing.assert_array_equal(st_a[1, 2], np.zeros(4, dtype=np.float32))
        np.testing.assert_array_equal(st_a[9], np.zeros((k, 4), dtype=np.float32))

        # Arm B (collect_arm_b_pairs=True) emits identical 4D stats + only reciprocal active (0, 7) pair
        st_b, u_b, v_b, kf_b, kr_b, j_b = build_evo_v5_gauss_dca_edge_stats_numpy(
            seq_len=seq_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            col_active=col_active,
            gauss_dca_j_pairs=jpairs,
            gdca_active=True,
            collect_arm_b_pairs=True,
        )
        np.testing.assert_array_equal(st_a, st_b)
        np.testing.assert_array_equal(u_b, np.array([0], dtype=np.int32))
        np.testing.assert_array_equal(v_b, np.array([7], dtype=np.int32))
        np.testing.assert_array_equal(kf_b, np.array([1], dtype=np.int16))
        np.testing.assert_array_equal(kr_b, np.array([1], dtype=np.int16))
        np.testing.assert_allclose(j_b[0], j07, atol=1.0e-6)

    def test_evo_v5_padded_vs_packed_and_numpy_edge_parity_and_grad_flow(self) -> None:
        torch.manual_seed(7003)
        cfg = EvoTowerV5Config.for_hidden_dim(32, num_layers=2, k_neighbors=16, j_low_rank=8, dropout=0.0)
        model = EvoTowerV5(cfg)
        model.eval()

        s1 = build_synthetic_evo_v5_sample(cfg.to_dict(), seed=7010)
        s2 = build_synthetic_evo_v5_sample(cfg.to_dict(), seed=7011)
        b_pad = collate_evo_v5_batch([s1, s2])
        b_pack = collate_evo_v5_packed([s1, s2], pad_multiple=32)

        # Edge feature parity: PyTorch padded vs PyTorch packed vs pure NumPy
        ef_pad = compute_evo_v5_edge_features_torch(
            b_pad["nbr_idx"],
            b_pad["edge_mask"],
            b_pad["rev_edge_slot"],
            b_pad["apc_mi_val"],
            b_pad["gauss_dca_frob"],
            b_pad["is_local_seq"],
            b_pad["gauss_dca_edge_stats"],
            max_rel_pos=cfg.max_rel_pos,
        )
        ef_pack = compute_evo_v5_edge_features_packed_torch(
            b_pack["local_pos"],
            b_pack["nbr_local_idx"],
            b_pack["edge_mask"],
            b_pack["rev_edge_slot"],
            b_pack["apc_mi_val"],
            b_pack["gauss_dca_frob"],
            b_pack["is_local_seq"],
            b_pack["gauss_dca_edge_stats"],
            max_rel_pos=cfg.max_rel_pos,
        )
        ef_np = compute_evo_v5_edge_features_numpy(
            s1.nbr_idx,
            s1.edge_mask,
            s1.rev_edge_slot,
            s1.apc_mi_val,
            s1.gauss_dca_frob,
            s1.is_local_seq,
            s1.gauss_dca_edge_stats,
            max_rel_pos=cfg.max_rel_pos,
        )
        self.assertEqual(ef_pad.shape[-1], 75)
        self.assertEqual(ef_pack.shape[-1], 75)
        self.assertEqual(ef_np.shape[-1], 75)
        np.testing.assert_allclose(ef_pad[0, : s1.seq_len].numpy(), ef_np, atol=1.0e-7)
        np.testing.assert_allclose(ef_pack[: s1.seq_len].numpy(), ef_np, atol=1.0e-7)

        # Full EvoTowerV5 padded vs packed forward parity < 1e-5
        with torch.no_grad():
            o_pad = model(b_pad, return_aux=False, materialize_dense_j=True)
            o_pack = model(b_pack, return_aux=False, materialize_dense_j=True)
        l1 = s1.seq_len
        l2 = s2.seq_len
        self.assertLess(float((o_pad.h_i[0, :l1] - o_pack.h_i[:l1]).abs().max()), 1.0e-5)
        self.assertLess(float((o_pad.h_i[1, :l2] - o_pack.h_i[l1 : l1 + l2]).abs().max()), 1.0e-5)
        self.assertLess(float((o_pad.J_ij[0, :l1] - o_pack.J_ij[:l1]).abs().max()), 1.0e-5)
        self.assertLess(float((o_pad.indel_hmm_logits[0, :l1] - o_pack.indel_hmm_logits[:l1]).abs().max()), 1.0e-5)
        self.assertLess(float((o_pad.ins_aa_logits[0, :l1] - o_pack.ins_aa_logits[:l1]).abs().max()), 1.0e-5)

        # Sensitivity & gradient flow through the 4D GaussDCA edge feature channels [71..75)
        model.train()
        b_grad = collate_evo_v5_batch([s1])
        b_grad["gauss_dca_edge_stats"] = b_grad["gauss_dca_edge_stats"].clone().requires_grad_(True)
        out_g = model(b_grad, return_aux=False, materialize_dense_j=True)
        loss = out_g.h_i.pow(2).mean() + out_g.J_ij.pow(2).mean()
        loss.backward()
        g_stats = b_grad["gauss_dca_edge_stats"].grad
        assert g_stats is not None
        self.assertTrue(bool(torch.all(torch.isfinite(g_stats))))
        self.assertGreater(float(g_stats.abs().max()), 1.0e-6)


if __name__ == "__main__":
    unittest.main()
