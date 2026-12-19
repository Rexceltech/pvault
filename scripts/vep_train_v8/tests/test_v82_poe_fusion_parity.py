# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit, wire-format, regime, fail-closed, and Rust-golden parity tests for `v8.2` PoE fusion."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ..constants import (
    EVO_V6_MODEL_ARCH,
    NUM_AA_CHANNELS,
    PVVEP08_HEADER_BYTES,
    PVVEP08_MAX_INFO_GAIN_NATS,
    STRUCT3D_V4_MODEL_ARCH,
    FusionMode,
    StructureModality,
)
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from ..physics.fusion import (
    EvoInferOutput,
    Struct3dInferOutput,
    fuse_pvvep08_towers_numpy,
)
from ..wire.export import export_pvvep08_binary
from ..wire.format import (
    MmapPvvep08Model,
    Pvvep08Header,
    compute_pvvep08_header_crc32c,
    parse_fusion_mode,
)


def _make_golden_towers() -> tuple[Struct3dInferOutput, EvoInferOutput, np.ndarray]:
    seq_len, k = 8, 2
    wt = np.arange(seq_len, dtype=np.int64) % NUM_AA_CHANNELS
    h3 = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    he = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    for i in range(seq_len):
        for a in range(NUM_AA_CHANNELS):
            h3[i, a] = np.float32(((i * 17 + a * 31) % 23) * 0.07 - 0.77)
            he[i, a] = np.float32(((i * 13 + a * 29 + 7) % 19) * 0.09 - 0.81)
    nbr = np.zeros((seq_len, k), dtype=np.int32)
    emask = np.zeros((seq_len, k), dtype=np.bool_)
    s3d = Struct3dInferOutput(
        h_i=h3,
        j_ij=np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32),
        nbr_idx=nbr,
        edge_mask=emask,
        indel_hmm_logits=np.zeros((seq_len, 4), dtype=np.float32),
        ins_aa_logits=np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32),
    )
    evo = EvoInferOutput(
        h_i=he,
        j_ij=np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32),
        nbr_idx=nbr,
        edge_mask=emask,
        hopfield_w=None,
        hopfield_gamma_eff=None,
        indel_hmm_logits=np.zeros((seq_len, 4), dtype=np.float32),
        ins_aa_logits=np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32),
    )
    return s3d, evo, wt


class TestV82PoeFusionAndWire(unittest.TestCase):
    def test_v82_header_wire_export_and_fail_closed_validation(self) -> None:
        for alias in (3, "3", "v82_poe", "v82-poe", "poe_f1", "poe-f1", "v82", "additive_bayesian_poe_v82"):
            self.assertEqual(parse_fusion_mode(alias), FusionMode.ADDITIVE_BAYESIAN_POE_V82)
        with self.assertRaises(ValueError):
            parse_fusion_mode(4)
        with self.assertRaises(ValueError):
            parse_fusion_mode(True)

        torch.manual_seed(82)
        s3d_cfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4)
        evo_cfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=0)
        s3d_m = Struct3dTowerV4(s3d_cfg).eval()
        evo_m = EvoTowerV6(evo_cfg).eval()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s3d_ckpt = root / "s3d.pt"
            evo_ckpt = root / "evo.pt"
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()}, s3d_ckpt)
            torch.save({"model_arch": EVO_V6_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": evo_m.state_dict()}, evo_ckpt)

            # Default locked PoE-F1: (+0.0, +0.0)
            out_poe = root / "v82_poe.pvvep"
            meta = export_pvvep08_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_poe,
                fusion_mode="v82_poe",
                auto_synthetic_verify=False,
            )
            self.assertEqual(meta["fusion_mode"], "ADDITIVE_BAYESIAN_POE_V82")
            raw = bytearray(out_poe.read_bytes())
            self.assertEqual(raw[300], 3)
            self.assertEqual(raw[324:332], b"\x00" * 8)
            with MmapPvvep08Model(out_poe) as mm:
                self.assertIs(mm.header.fusion_mode_enum, FusionMode.ADDITIVE_BAYESIAN_POE_V82)

            # Custom valid priors (0.50, 0.87)
            out_r174 = root / "v82_r174.pvvep"
            export_pvvep08_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_r174,
                fusion_mode="poe_f1",
                s3d_info_gain_nats=0.50,
                evo_info_gain_nats=0.87,
                auto_synthetic_verify=False,
            )
            with MmapPvvep08Model(out_r174) as mm:
                self.assertAlmostEqual(mm.header.s3d_info_gain_nats, 0.50, places=6)
                self.assertAlmostEqual(mm.header.evo_info_gain_nats, 0.87, places=6)

            # Mutating mode 3 to invalid priors or mode=4 fails closed
            over_ln20 = struct.unpack("<f", struct.pack("<I", 0x403F_BA15))[0]
            for bad_s3d, bad_evo in (
                (0.50, 0.0),
                (0.0, 0.50),
                (-0.0, 0.0),
                (0.0, -0.0),
                (-0.1, 0.5),
                (float("nan"), 0.5),
                (float("inf"), 0.5),
                (over_ln20, 0.5),
                (0.5, over_ln20),
            ):
                mut = bytearray(raw[:PVVEP08_HEADER_BYTES])
                mut[324:332] = struct.pack("<ff", bad_s3d, bad_evo)
                mut[68:72] = struct.pack("<I", compute_pvvep08_header_crc32c(bytes(mut)))
                with self.assertRaises(ValueError):
                    Pvvep08Header.unpack_checked(bytes(mut))

            mut4 = bytearray(raw[:PVVEP08_HEADER_BYTES])
            mut4[300] = 4
            mut4[68:72] = struct.pack("<I", compute_pvvep08_header_crc32c(bytes(mut4)))
            with self.assertRaises(ValueError):
                Pvvep08Header.unpack_checked(bytes(mut4))

    def test_v82_all_regimes_gap_guard_and_fail_closed_api(self) -> None:
        s3d, evo, wt = _make_golden_towers()
        seq_len = len(wt)
        all_t = np.ones((seq_len,), dtype=np.bool_)
        all_f = np.zeros((seq_len,), dtype=np.bool_)
        zeros_c3 = np.zeros((seq_len,), dtype=np.float32)
        ts_dual = np.array(
            [
                [0.9, 0.0, 0.0, 0.0],
                [0.1, 1.0, 0.1, 0.0],
                [0.8, 0.0, 0.1, 0.0],
                [0.5, 0.0, 1.0, 0.0],  # gap_frac == 1.0 guard
                [0.5, 1.0, 0.1, 0.0],
                [0.6, 0.4, 0.2, 0.0],
                [0.6, 0.2, 0.1, 0.0],
                [0.5, float("nan"), 0.1, 0.0],
            ],
            dtype=np.float32,
        )

        # Fail-closed: missing tier_scalars when evo_out is not None
        with self.assertRaises(ValueError):
            fuse_pvvep08_towers_numpy(
                s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_t,
                tier_neff=50.0, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
                coord_valid=all_t, structure_modality=StructureModality.EXPERIMENTAL,
                tier_scalars=None,
            )
        # Fail-closed: wrong tier_scalars shape
        for bad_shape in ((seq_len, 3), (seq_len + 1, 4), (seq_len * 4,)):
            with self.assertRaises(ValueError):
                fuse_pvvep08_towers_numpy(
                    s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_t,
                    tier_neff=50.0, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
                    coord_valid=all_t, structure_modality=StructureModality.EXPERIMENTAL,
                    tier_scalars=np.zeros(bad_shape, dtype=np.float32),
                )
        # Fail-closed: missing coord_valid / structure_modality when s3d_out is not None
        with self.assertRaises(ValueError):
            fuse_pvvep08_towers_numpy(
                s3d_out=s3d, evo_out=None, wt_aa=wt, c_3d=zeros_c3, has_msa_col=None,
                tier_neff=0.0, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            )

        # Dual deep MSA: regimes 1, 2, 3, and 9 (gap_frac == 1.0)
        plddt_dual = np.array([90.0, 30.0, 35.0, 90.0, 90.0, 55.0, 70.0, 90.0], dtype=np.float32)
        out_deep = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_t,
            tier_neff=10_000.0, shell_log1p_neff=(0.0,) * 5,
            fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=all_t, structure_modality=StructureModality.ALPHAFOLD,
            plddt=plddt_dual, tier_scalars=ts_dual,
        )
        self.assertAlmostEqual(float(out_deep.alpha_3d[0] + out_deep.beta_evo[0]), 1.0, places=6)
        self.assertEqual(float(out_deep.alpha_3d[1]), 0.0)
        self.assertAlmostEqual(float(out_deep.beta_evo[1]), 0.25, delta=2e-3)
        self.assertEqual(float(out_deep.alpha_3d[2]), 0.0)
        self.assertAlmostEqual(float(out_deep.beta_evo[2]), 0.50, delta=2e-3)
        # gap_frac == 1.0 (site 3) and NaN div_rate (site 7) MUST match div_rate == 1.0 (site 4)
        self.assertEqual(float(out_deep.alpha_3d[3]), float(out_deep.alpha_3d[4]))
        self.assertEqual(float(out_deep.beta_evo[3]), float(out_deep.beta_evo[4]))
        self.assertEqual(float(out_deep.beta_evo[7]), float(out_deep.beta_evo[4]))
        self.assertTrue(np.all(out_deep.alpha_3d + out_deep.beta_evo <= 1.0 + 1e-6))

        # 0-ULP identity to v8.1 on Dual DeNovo orphan and 3D-only
        for use_evo in (evo, None):
            v81 = fuse_pvvep08_towers_numpy(
                s3d_out=s3d, evo_out=use_evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_f,
                tier_neff=0.0, fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
                coord_valid=all_t, structure_modality=StructureModality.ALPHAFOLD, plddt=plddt_dual,
            )
            v82 = fuse_pvvep08_towers_numpy(
                s3d_out=s3d, evo_out=use_evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_f,
                tier_neff=0.0, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
                coord_valid=all_t, structure_modality=StructureModality.ALPHAFOLD,
                plddt=plddt_dual, tier_scalars=ts_dual if use_evo is not None else None,
            )
            self.assertTrue(np.array_equal(v82.alpha_3d, v81.alpha_3d))
            self.assertTrue(np.array_equal(v82.beta_evo, v81.beta_evo))
            self.assertEqual(v82.sigma_fused_nats, v81.sigma_fused_nats)

        # MSA-only deep & shallow (no blow-up, cons_site applied)
        for neff, exp_m in ((200.0, 200.0 / 208.0), (2.0, 0.2)):
            msa_only = fuse_pvvep08_towers_numpy(
                s3d_out=None, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_t,
                tier_neff=neff, shell_log1p_neff=(0.0,) * 5,
                fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82, tier_scalars=ts_dual,
            )
            self.assertAlmostEqual(float(msa_only.beta_evo[0]), exp_m, places=6)
            self.assertAlmostEqual(float(msa_only.beta_evo[1]), exp_m * (1.0 - 0.5 * exp_m), places=6)
            self.assertTrue(np.all(msa_only.alpha_3d == 0.0))

        # 100%-IDR orphan continuous across pLDDT=40, sigma finite, c_3d==0 at pLDDT<=40
        plddt_ramp = np.array([0.0, 30.0, 40.0, 40.1, 41.5, 55.0, 70.0, 90.0], dtype=np.float32)
        ramp = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=None, wt_aa=wt, c_3d=zeros_c3, has_msa_col=None,
            tier_neff=0.0, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=all_t, structure_modality=StructureModality.ALPHAFOLD, plddt=plddt_ramp,
        )
        self.assertEqual(float(ramp.c_3d[2]), 0.0)
        self.assertGreater(float(ramp.c_3d[3]), 0.0)
        self.assertAlmostEqual(float(ramp.alpha_3d[2]), 0.05, places=6)
        self.assertAlmostEqual(float(ramp.alpha_3d[3]), 0.05, places=6)
        self.assertTrue(np.all(np.diff(ramp.alpha_3d) >= 0.0))

        # Non-overlapping 3D + MSA domains -> max_sum == 1.0 -> norm == 1.0
        non_ov = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3,
            has_msa_col=np.array([False] * 4 + [True] * 4, dtype=np.bool_),
            tier_neff=200.0, shell_log1p_neff=(0.0,) * 5,
            fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=np.array([True] * 4 + [False] * 4, dtype=np.bool_),
            structure_modality=StructureModality.EXPERIMENTAL, tier_scalars=ts_dual,
        )
        self.assertTrue(np.all(non_ov.alpha_3d[:4] == 1.0))
        self.assertTrue(np.all(non_ov.beta_evo[:4] == 0.0))

        # Verify PVVEP08_MAX_INFO_GAIN_NATS exact bit pattern preserved
        self.assertEqual(struct.unpack("<I", struct.pack("<f", PVVEP08_MAX_INFO_GAIN_NATS))[0], 0x403F_BA14)

    def test_v82_python_rust_golden_numerical_parity(self) -> None:
        """Exact golden vectors matched verbatim against Rust `test_pvvep08_v82_python_rust_golden_numerical_parity` (< 1e-6)."""
        s3d, evo, wt = _make_golden_towers()
        seq_len = len(wt)
        zeros_c3 = np.zeros((seq_len,), dtype=np.float32)
        ts1 = np.array(
            [
                [0.9, 0.0, 0.0, 0.0],
                [0.1, 1.0, 0.1, 0.0],
                [0.8, 0.0, 0.1, 0.0],
                [0.5, 0.2, 0.0, 0.0],
                [0.5, 0.0, 1.0, 0.0],
                [0.6, 0.4, 0.2, 0.0],
                [0.5, 0.1, 0.0, 0.0],
                [0.2, float("nan"), 0.1, 0.0],
            ],
            dtype=np.float32,
        )
        cv1 = np.array([True, True, True, True, True, True, True, False], dtype=np.bool_)
        hmc1 = np.array([True, True, True, False, True, True, False, True], dtype=np.bool_)
        plddt1 = np.array([90.0, 30.0, 35.0, 40.0, 55.0, 70.0, 90.0, 90.0], dtype=np.float32)

        # Case 1: dual_mixed_poe_f1
        out1 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc1,
            tier_neff=200.0, shell_log1p_neff=(0.0, 1.0, 2.0, 0.5, 0.0),
            s3d_potts_temp=1.25, evo_potts_temp=0.90,
            fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=cv1, structure_modality=StructureModality.ALPHAFOLD,
            plddt=plddt1, tier_scalars=ts1,
        )
        self.assertTrue(np.allclose(out1.c_3d, [1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out1.m_evo, [0.9615384, 0.9615384, 0.9615384, 0.0, 0.9615384, 0.9615384, 0.0, 0.9615384], atol=1e-6))
        self.assertTrue(np.allclose(out1.alpha_3d, [0.5098040, 0.0, 0.0, 0.0254902, 0.1323529, 0.4117647, 0.5098040, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out1.beta_evo, [0.4901961, 0.2545249, 0.4901961, 0.0, 0.2545249, 0.3959276, 0.0, 0.2545249], atol=1e-6))
        self.assertAlmostEqual(float(out1.fused_single_de_nats[0, 1]), 0.7185882633, places=6)
        self.assertAlmostEqual(float(out1.fused_single_de_nats[4, 7]), 0.2873891423, places=6)
        self.assertAlmostEqual(float(out1.sigma_fused_nats), 0.2377183014, places=6)

        # Case 2: dual_shallow_r174
        out2 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc1,
            tier_neff=2.0, shell_log1p_neff=(0.0,) * 5,
            s3d_potts_temp=1.25, evo_potts_temp=0.90,
            fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            s3d_info_gain_nats=0.50, evo_info_gain_nats=0.87,
            coord_valid=cv1, structure_modality=StructureModality.ALPHAFOLD,
            plddt=plddt1, tier_scalars=ts1,
        )
        self.assertTrue(np.allclose(out2.alpha_3d, [0.7418398, 0.0, 0.0, 0.0370920, 0.3338279, 0.7121662, 0.7418398, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out2.beta_evo, [0.2581602, 0.2323442, 0.2581602, 0.0, 0.2323442, 0.2478338, 0.0, 0.2323442], atol=1e-6))
        self.assertAlmostEqual(float(out2.fused_single_de_nats[0, 1]), 0.5905044517, places=6)
        self.assertAlmostEqual(float(out2.fused_single_de_nats[4, 7]), 0.2742729932, places=6)
        self.assertAlmostEqual(float(out2.sigma_fused_nats), 0.2465951711, places=6)

        # Case 3: non_overlapping
        out3 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3,
            has_msa_col=np.array([False] * 4 + [True] * 4, dtype=np.bool_),
            tier_neff=200.0, shell_log1p_neff=(0.0,) * 5,
            s3d_potts_temp=1.25, evo_potts_temp=0.90,
            fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=np.array([True] * 4 + [False] * 4, dtype=np.bool_),
            structure_modality=StructureModality.EXPERIMENTAL,
            plddt=None, tier_scalars=ts1,
        )
        self.assertTrue(np.allclose(out3.alpha_3d, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out3.beta_evo, [0.0, 0.0, 0.0, 0.0, 0.4992604, 0.7766272, 0.9153106, 0.4992604], atol=1e-6))
        self.assertAlmostEqual(float(out3.fused_single_de_nats[0, 1]), 0.4479999900, places=6)
        self.assertAlmostEqual(float(out3.fused_single_de_nats[4, 7]), 0.5491864078, places=6)
        self.assertAlmostEqual(float(out3.sigma_fused_nats), 0.3840263783, places=6)

        # Case 4: orphan_idr_30
        out4 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=None, wt_aa=wt, c_3d=zeros_c3, has_msa_col=None,
            tier_neff=0.0, s3d_potts_temp=1.25, evo_potts_temp=0.90,
            fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=cv1, structure_modality=StructureModality.ALPHAFOLD,
            plddt=np.full((seq_len,), 30.0, dtype=np.float32), tier_scalars=None,
        )
        self.assertTrue(np.all(out4.c_3d == 0.0))
        self.assertTrue(np.allclose(out4.alpha_3d, [0.0375] * 7 + [0.0], atol=1e-6))
        self.assertAlmostEqual(float(out4.fused_single_de_nats[0, 1]), 0.0168000003, places=6)
        self.assertAlmostEqual(float(out4.fused_single_de_nats[4, 7]), 0.0020999999, places=6)
        self.assertAlmostEqual(float(out4.sigma_fused_nats), 0.0139401618, places=6)


if __name__ == "__main__":
    unittest.main()
