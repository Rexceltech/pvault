# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit, wire-format, monotonicity, and Rust-golden parity tests for `v8.1` first-principles reliability fusion."""

from __future__ import annotations

import math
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
    IndelPhysicsMode,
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


def _make_deterministic_towers(seq_len: int = 16) -> tuple[Struct3dInferOutput, EvoInferOutput, np.ndarray]:
    rng = np.random.default_rng(19181)
    k = 4
    wt = np.arange(seq_len, dtype=np.int64) % NUM_AA_CHANNELS
    nbr = np.zeros((seq_len, k), dtype=np.int32)
    emask = np.zeros((seq_len, k), dtype=np.bool_)
    for i in range(seq_len):
        slot = 0
        for d in (-2, -1, 1, 2):
            j = i + d
            if 0 <= j < seq_len and slot < k:
                nbr[i, slot] = j
                emask[i, slot] = True
                slot += 1
    s3d = Struct3dInferOutput(
        h_i=rng.normal(0.0, 0.7, size=(seq_len, NUM_AA_CHANNELS)).astype(np.float32),
        j_ij=np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32),
        nbr_idx=nbr,
        edge_mask=emask,
        indel_hmm_logits=np.zeros((seq_len, 4), dtype=np.float32),
        ins_aa_logits=np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32),
    )
    evo = EvoInferOutput(
        h_i=rng.normal(0.0, 0.9, size=(seq_len, NUM_AA_CHANNELS)).astype(np.float32),
        j_ij=np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32),
        nbr_idx=nbr,
        edge_mask=emask,
        hopfield_w=None,
        hopfield_gamma_eff=None,
        indel_hmm_logits=np.zeros((seq_len, 4), dtype=np.float32),
        ins_aa_logits=np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32),
    )
    return s3d, evo, wt


class TestV81FusionAndWire(unittest.TestCase):
    def test_v81_header_wire_export_and_fail_closed_validation(self) -> None:
        self.assertEqual(parse_fusion_mode("v81_fp"), FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81)
        self.assertEqual(parse_fusion_mode("v81-fp"), FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81)
        self.assertEqual(parse_fusion_mode(2), FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81)
        self.assertEqual(
            struct.unpack("<I", struct.pack("<f", PVVEP08_MAX_INFO_GAIN_NATS))[0],
            0x403F_BA14,
        )

        torch.manual_seed(81)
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

            # Export v8.1 with r_evo = 1.74 and C2 indel physics
            out_v81 = root / "v81_c2.pvvep"
            meta = export_pvvep08_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_v81,
                fusion_mode="v81_fp",
                indel_phys_mode="c2",
                s3d_info_gain_nats=0.50,
                evo_info_gain_nats=0.87,
                auto_synthetic_verify=False,
            )
            self.assertEqual(meta["fusion_mode"], "FIRST_PRINCIPLES_RELIABILITY_V81")
            self.assertEqual(meta["indel_phys_mode"], "c2_fix_ins_bbvol_anmclos")

            raw = bytearray(out_v81.read_bytes())
            self.assertEqual(raw[300], 2)
            self.assertEqual(raw[302], 1)
            self.assertEqual(struct.unpack("<ff", raw[324:332]), (np.float32(0.50), np.float32(0.87)))
            self.assertEqual(bytes(raw[332:PVVEP08_HEADER_BYTES]), b"\x00" * 180)
            with MmapPvvep08Model(out_v81) as mm:
                self.assertIs(mm.header.fusion_mode_enum, FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81)
                self.assertIs(mm.header.indel_phys_mode_enum, IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS)
                self.assertAlmostEqual(mm.header.s3d_info_gain_nats, 0.50, places=6)
                self.assertAlmostEqual(mm.header.evo_info_gain_nats, 0.87, places=6)

            # Mutating to invalid info-gain values must fail closed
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

            # v8.0 modes 0/1 must reject non-zero info-gain priors (including -0.0)
            for v80_mode in (0, 1):
                for bad_pair in ((0.5, 0.87), (-0.0, 0.0)):
                    mut = bytearray(raw[:PVVEP08_HEADER_BYTES])
                    mut[300] = v80_mode
                    mut[324:332] = struct.pack("<ff", *bad_pair)
                    mut[68:72] = struct.pack("<I", compute_pvvep08_header_crc32c(bytes(mut)))
                    with self.assertRaises(ValueError):
                        Pvvep08Header.unpack_checked(bytes(mut))

    def test_v81_scenarios_monotonicity_orphan_idr_and_fail_closed_api(self) -> None:
        seq_len = 16
        s3d, evo, wt = _make_deterministic_towers(seq_len)
        all_true = np.ones((seq_len,), dtype=np.bool_)
        zeros_c3 = np.zeros((seq_len,), dtype=np.float32)

        # Fail-closed when coord_valid / structure_modality omitted for fusion_mode == 2
        with self.assertRaises(ValueError):
            fuse_pvvep08_towers_numpy(
                s3d_out=s3d,
                evo_out=evo,
                wt_aa=wt,
                c_3d=zeros_c3,
                has_msa_col=all_true,
                tier_neff=50.0,
                fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            )

        # 1. Crystal + Deep (r_evo = 1.0 vs r_evo = 1.74) & Crystal + Shallow (N_eff = 2)
        f_eq = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_true,
            tier_neff=200.0, shell_log1p_neff=(0.0,) * 5,
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            coord_valid=all_true, structure_modality=StructureModality.EXPERIMENTAL,
        )
        m_deep = 200.0 / 208.0
        self.assertAlmostEqual(float(f_eq.c_3d[0]), 1.0, places=6)
        self.assertAlmostEqual(float(f_eq.m_evo[0]), m_deep, places=6)
        self.assertAlmostEqual(float(f_eq.alpha_3d[0]), 1.0 / (1.0 + m_deep), places=6)

        f_174 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_true,
            tier_neff=200.0, shell_log1p_neff=(0.0,) * 5,
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            s3d_info_gain_nats=0.50, evo_info_gain_nats=0.87,
            coord_valid=all_true, structure_modality=StructureModality.EXPERIMENTAL,
        )
        r_evo = float(np.float32(0.87)) / float(np.float32(0.50))
        self.assertAlmostEqual(float(f_174.beta_evo[0]), (r_evo * m_deep) / (1.0 + r_evo * m_deep), places=6)

        f_shallow = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_true,
            tier_neff=2.0, shell_log1p_neff=(0.0,) * 5,
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            s3d_info_gain_nats=0.50, evo_info_gain_nats=0.87,
            coord_valid=all_true, structure_modality=StructureModality.EXPERIMENTAL,
        )
        self.assertAlmostEqual(float(f_shallow.m_evo[0]), 0.2, places=6)
        self.assertGreater(float(f_shallow.alpha_3d[0]), float(f_shallow.beta_evo[0]))

        # 2. Viral >90%-ID clade: tier_neff=1.0, n_div=25.0
        s0 = float(np.float32(math.log(501.0)))
        f_viral = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=evo, wt_aa=wt, c_3d=zeros_c3, has_msa_col=all_true,
            tier_neff=1.0, shell_log1p_neff=(s0, 0.0, 0.0, 0.0, 0.0),
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            coord_valid=all_true, structure_modality=StructureModality.EXPERIMENTAL,
        )
        self.assertAlmostEqual(float(f_viral.m_evo[0]), 25.0 / 33.0, places=5)

        # 3. Continuous monotonicity across pLDDT in {0, 30, 40, 40.1, 41.0, 41.5, 55, 70, 90} (--3d-only)
        plddts = np.array([0.0, 30.0, 40.0, 40.1, 41.0, 41.5, 55.0, 70.0, 90.0] + [90.0] * 7, dtype=np.float32)
        f_mono = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=None, wt_aa=wt, c_3d=zeros_c3, has_msa_col=None,
            tier_neff=0.0, fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            coord_valid=all_true, structure_modality=StructureModality.ALPHAFOLD, plddt=plddts,
        )
        expected_alpha = [0.005, 0.0375, 0.05, 0.05, 0.05, 0.05, 0.5, 1.0, 1.0]
        for idx, exp_a in enumerate(expected_alpha):
            self.assertAlmostEqual(float(f_mono.alpha_3d[idx]), exp_a, places=6)
            if idx > 0:
                self.assertGreaterEqual(float(f_mono.alpha_3d[idx]), float(f_mono.alpha_3d[idx - 1]))
        self.assertEqual(float(f_mono.c_3d[0]), 0.0)
        self.assertEqual(float(f_mono.c_3d[2]), 0.0)
        self.assertGreater(float(f_mono.c_3d[3]), 0.0)

        # 4. 100%-IDR orphan (pLDDT=30, N_eff=0): c_3d==0, alpha_3d==0.0375, sigma_fused_nats != 1e-3 floor
        f_idr = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=None, wt_aa=wt, c_3d=zeros_c3, has_msa_col=None,
            tier_neff=0.0, fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            coord_valid=all_true, structure_modality=StructureModality.ALPHAFOLD,
            plddt=np.full((seq_len,), 30.0, dtype=np.float32),
        )
        self.assertTrue(np.all(f_idr.c_3d == 0.0))
        self.assertTrue(np.allclose(f_idr.alpha_3d, 0.0375, atol=1e-6))
        self.assertGreater(f_idr.sigma_fused_nats, 1e-2)

        # 5. StructureModality.NONE must abstain completely
        f_none = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=None, wt_aa=wt, c_3d=zeros_c3, has_msa_col=None,
            tier_neff=0.0, fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            coord_valid=all_true, structure_modality=StructureModality.NONE,
            plddt=np.full((seq_len,), 90.0, dtype=np.float32),
        )
        self.assertTrue(np.all(f_none.c_3d == 0.0))
        self.assertTrue(np.all(f_none.alpha_3d == 0.0))

    def test_v81_python_rust_golden_numerical_parity(self) -> None:
        """Exact golden vectors matched verbatim against Rust `test_pvvep08_v81_python_rust_golden_numerical_parity` (< 1e-6)."""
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
        cv = np.array([True, True, True, True, True, True, True, False], dtype=np.bool_)
        hmc = np.array([True, True, False, False, True, True, False, True], dtype=np.bool_)
        zeros_c3 = np.zeros((seq_len,), dtype=np.float32)

        # Case 1: af2_mixed_r174
        out1 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d,
            evo_out=evo,
            wt_aa=wt,
            c_3d=zeros_c3,
            has_msa_col=hmc,
            tier_neff=12.0,
            shell_log1p_neff=(0.0, 1.0, 2.0, 0.5, 0.0),
            s3d_potts_temp=1.25,
            evo_potts_temp=0.90,
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            s3d_info_gain_nats=0.50,
            evo_info_gain_nats=0.87,
            coord_valid=cv,
            structure_modality=StructureModality.ALPHAFOLD,
            plddt=np.array([30.0, 40.0, 40.5, 41.5, 55.0, 70.0, 90.0, 90.0], dtype=np.float32),
        )
        self.assertTrue(np.allclose(out1.c_3d, [0.0, 0.0, 0.0166667, 0.05, 0.5, 1.0, 1.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out1.m_evo, [0.6, 0.6, 0.0, 0.0, 0.6, 0.6, 0.0, 0.6], atol=1e-6))
        self.assertTrue(np.allclose(out1.alpha_3d, [0.0, 0.0, 0.05, 0.05, 0.1943005, 0.4892368, 1.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out1.beta_evo, [0.6, 0.6, 0.0, 0.0, 0.4056995, 0.5107632, 0.0, 0.6], atol=1e-6))
        self.assertAlmostEqual(float(out1.fused_single_de_nats[0, 1]), 0.6000000477, places=6)
        self.assertAlmostEqual(float(out1.fused_single_de_nats[4, 7]), 0.4571502728, places=6)
        self.assertAlmostEqual(float(out1.sigma_fused_nats), 0.3255658335, places=6)

        # Case 2: orphan_idr_30
        out2 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d,
            evo_out=None,
            wt_aa=wt,
            c_3d=zeros_c3,
            has_msa_col=None,
            tier_neff=0.0,
            s3d_potts_temp=1.25,
            evo_potts_temp=0.90,
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            s3d_info_gain_nats=0.50,
            evo_info_gain_nats=0.87,
            coord_valid=cv,
            structure_modality=StructureModality.ALPHAFOLD,
            plddt=np.full((seq_len,), 30.0, dtype=np.float32),
        )
        self.assertTrue(np.all(out2.c_3d == 0.0))
        self.assertTrue(np.all(out2.m_evo == 0.0))
        self.assertTrue(np.allclose(out2.alpha_3d, [0.0375] * 7 + [0.0], atol=1e-6))
        self.assertTrue(np.all(out2.beta_evo == 0.0))
        self.assertAlmostEqual(float(out2.fused_single_de_nats[0, 1]), 0.0168000003, places=6)
        self.assertAlmostEqual(float(out2.fused_single_de_nats[4, 7]), 0.0020999999, places=6)
        self.assertAlmostEqual(float(out2.sigma_fused_nats), 0.0139401618, places=6)

        # Case 3: viral_clade_crys
        s0 = float(np.float32(math.log(501.0)))
        out3 = fuse_pvvep08_towers_numpy(
            s3d_out=s3d,
            evo_out=evo,
            wt_aa=wt,
            c_3d=zeros_c3,
            has_msa_col=hmc,
            tier_neff=1.0,
            shell_log1p_neff=(s0, 0.0, 0.0, 0.0, 0.0),
            s3d_potts_temp=1.25,
            evo_potts_temp=0.90,
            fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
            s3d_info_gain_nats=0.50,
            evo_info_gain_nats=0.87,
            coord_valid=cv,
            structure_modality=StructureModality.EXPERIMENTAL,
            plddt=None,
        )
        self.assertTrue(np.allclose(out3.c_3d, [1.0] * 7 + [0.0], atol=1e-6))
        self.assertTrue(np.allclose(out3.m_evo, [0.7575758, 0.7575758, 0.0, 0.0, 0.7575758, 0.7575758, 0.0, 0.7575758], atol=1e-6))
        self.assertTrue(np.allclose(out3.alpha_3d, [0.4313726, 0.4313726, 1.0, 1.0, 0.4313726, 0.4313726, 1.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(out3.beta_evo, [0.5686275, 0.5686275, 0.0, 0.0, 0.5686275, 0.5686275, 0.0, 0.7575758], atol=1e-6))
        self.assertAlmostEqual(float(out3.fused_single_de_nats[0, 1]), 0.7618823988, places=6)
        self.assertAlmostEqual(float(out3.fused_single_de_nats[4, 7]), 0.6496470909, places=6)
        self.assertAlmostEqual(float(out3.sigma_fused_nats), 0.3604936220, places=6)


if __name__ == "__main__":
    unittest.main()
