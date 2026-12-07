# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & PyTorch-vs-NumPy parity tests for the zero-copy 64B-aligned PVVEP01 BLIS exporter."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vep_train.constants import (
    ModalityRegime,
    PVVEP02_ALIGN,
    PVVEP02_FLAG_EVO_USE_CLADE_SKIP,
    PVVEP02_FLAG_EVO_USE_JS_SHRINK,
    PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM,
    PVVEP02_FLAG_EVO_USE_PSSM_SKIP,
    PVVEP02_FLAG_HAS_EVO,
    PVVEP02_FLAG_HAS_STRUCT3D,
    PVVEP02_FUSION_C3D_GATED_ADDITIVE,
    PVVEP02_FUSION_GLOBAL,
    PVVEP02_FUSION_PER_RESIDUE_CONVEX,
    PVVEP02_HEADER_BYTES,
    PVVEP02_MAGIC,
    PVVEP02_VERSION,
    PVVEP_ALIGN,
    crc32c,
)
from vep_train.dataset import PvvshdCorpus
from vep_train.export_pvvep import (
    MmapPvvep02Model,
    MmapPvvepModel,
    Pvvep02Header,
    _PVVEP02_HEADER_STRUCT,
    blis_linear_numpy,
    export_pvvep02_binary,
    export_pvvep_binary,
    numpy_infer_pvvep,
    numpy_infer_pvvep02_evo,
    numpy_infer_pvvep02_struct3d,
    pack_linear_blis_packed_weights,
)
from vep_train.features import DualGraphConfig, build_compact_sample_numpy
from vep_train.tests.test_dataset import _write_synthetic_shard
from vep_train.tests.test_model_and_losses import _make_helix_coords

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestBlisPackingNoTorch(unittest.TestCase):
    def test_packed_weights_exact_with_and_without_tail(self) -> None:
        """Verifies exact PackedWeights `[N/16, K, 16] + [N%16, K]` BLIS layout across all tail sizes."""
        rng = np.random.default_rng(42)
        for out_dim in (2, 16, 20, 32, 128, 400):
            in_dim = 48
            w = rng.normal(0.0, 0.2, size=(out_dim, in_dim)).astype(np.float32)
            b = rng.normal(0.0, 0.1, size=(out_dim,)).astype(np.float32)
            x = rng.normal(0.0, 1.0, size=(5, 7, in_dim)).astype(np.float32)

            packed = pack_linear_blis_packed_weights(w)
            self.assertEqual(packed.size, out_dim * in_dim)
            y_blis = blis_linear_numpy(x, packed, b, out_dim, in_dim)
            y_ref = x @ w.T + b
            self.assertLess(float(np.max(np.abs(y_blis - y_ref))), 1.0e-5)


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestPvvep01ExportAndParityTorch(unittest.TestCase):
    def _save_mock_checkpoint(
        self,
        path: Path,
        seed: int,
        hidden_dim: int = 32,
        num_layers: int = 2,
        k_neighbors: int = 16,
        wrap_orig_mod: bool = False,
    ) -> None:
        from vep_train.model import VepModelConfig, VepPottsGnn

        torch.manual_seed(seed)
        cfg = VepModelConfig.for_hidden_dim(hidden_dim, num_layers=num_layers, k_neighbors=k_neighbors)
        model = VepPottsGnn(cfg)
        sd = {
            (f"_orig_mod.{k}" if wrap_orig_mod else k): v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        # Perturb EMA slightly so we also confirm EMA authority is selected over raw
        ema_sd = {k: (v * 0.97 + 0.01) for k, v in sd.items()}
        torch.save(
            {
                "epoch": 3,
                "global_step": 100,
                "weights_source": "ema",
                "model_config": cfg.to_dict(),
                "model_state_dict": sd,
                "ema_state_dict": ema_sd,
            },
            path,
        )

    def test_k1_and_k2_export_crc_and_3regime_parity(self) -> None:
        """INV-VEP-PVVEP01-FORMAT-1: K=1 and K=2 export, 64B alignment, zero aux, CRC rejection, < 1e-4 parity."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            entry = _write_synthetic_shard(shard_dir, "shard_000.pvvshd", [1])
            manifest = {"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}
            (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            gcfg = DualGraphConfig(k_neighbors=16, dual_3d_k=12, dual_apcmi_k=4, msa_local_k=6, msa_apcmi_k=10)
            with PvvshdCorpus(shard_dir, folds={1}) as corpus:
                s0 = replace(corpus[0], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=9))
                verify_samples = [
                    build_compact_sample_numpy(s0, is_training=False, forced_regime=reg, graph_cfg=gcfg)
                    for reg in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY, ModalityRegime.MSA_ONLY)
                ]
                del s0

            ckpt1 = root / "member1.pt"
            ckpt2 = root / "member2.pt"
            self._save_mock_checkpoint(ckpt1, seed=101, wrap_orig_mod=True)
            self._save_mock_checkpoint(ckpt2, seed=202, wrap_orig_mod=False)

            # 1. K=1 export + golden parity JSON
            out_k1 = root / "model_k1.pvvep"
            golden_p = root / "golden.json"
            meta_k1 = export_pvvep_binary(
                checkpoints=[ckpt1],
                out_path=out_k1,
                verify_samples=verify_samples,
                out_golden_json=golden_p,
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta_k1["num_members"], 1)
            self.assertEqual(meta_k1["aux_heads_exported"], 0)
            self.assertTrue(meta_k1["parity"]["passed"])
            self.assertLess(meta_k1["parity"]["overall_max_abs_diff"], 1.0e-4)
            self.assertTrue(golden_p.is_file())
            golden_data = json.loads(golden_p.read_text(encoding="utf-8"))
            self.assertEqual(len(golden_data["cases"]), 3)

            # 2. K=2 multi-member export + zero-copy mmap + 64B alignment + zero aux verification
            out_k2 = root / "model_k2.pvvep"
            meta_k2 = export_pvvep_binary(
                checkpoints=[ckpt1, ckpt2],
                out_path=out_k2,
                verify_samples=verify_samples,
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta_k2["num_members"], 2)
            self.assertEqual(meta_k2["aux_heads_exported"], 0)
            self.assertLess(meta_k2["parity"]["overall_max_abs_diff"], 1.0e-4)

            with MmapPvvepModel(out_k2) as mm:
                self.assertEqual(len(mm.members), 2)
                for m in mm.members:
                    for tname, off in m.tensor_offsets.items():
                        self.assertFalse(tname.startswith("aux_"))
                        self.assertEqual(off % PVVEP_ALIGN, 0)
                        self.assertFalse(m.tensors[tname].flags.owndata)
                h_np, j_np, ind_np = numpy_infer_pvvep(mm, verify_samples[0])
                self.assertEqual(h_np.shape, (36, 20))
                self.assertEqual(j_np.shape, (36, 16, 20, 20))
                self.assertEqual(ind_np.shape, (36, 2))
                self.assertLess(float(np.max(np.abs(h_np.sum(axis=-1)))), 1.0e-5)

            # 3. Fail-closed header CRC-32C and payload CRC-32C corruption detection
            bad_hdr = root / "corrupt_hdr.pvvep"
            raw = bytearray(out_k1.read_bytes())
            raw[100] ^= 0x01
            bad_hdr.write_bytes(raw)
            with self.assertRaises(ValueError):
                MmapPvvepModel(bad_hdr)

            bad_pay = root / "corrupt_pay.pvvep"
            raw2 = bytearray(out_k1.read_bytes())
            raw2[-5] ^= 0xFF
            bad_pay.write_bytes(raw2)
            with self.assertRaises(ValueError):
                MmapPvvepModel(bad_pay)


class TestPvvep02HeaderLayoutNoTorch(unittest.TestCase):
    def test_pvvep02_header_512b_exact_offsets_and_zero_torch_import(self) -> None:
        """Verifies exact 512-byte natural #[repr(C, align(64))] header layout and zero top-level torch import."""
        import struct
        import subprocess
        import sys

        self.assertEqual(PVVEP02_HEADER_BYTES, 512)
        self.assertEqual(_PVVEP02_HEADER_STRUCT.size, 512)
        # Verify exact Rust #[repr(C, align(64))] field offsets
        self.assertEqual(struct.calcsize("<8sIIQQQQQQI"), 68)  # header_crc32c at [68..72)
        self.assertEqual(struct.calcsize("<8sIIQQQQQQII"), 72)  # payload_sha256 at [72..104)
        self.assertEqual(struct.calcsize("<8sIIQQQQQQII32s"), 104)  # Struct3dTowerV2 block [104..184)
        self.assertEqual(struct.calcsize("<8sIIQQQQQQII32s16I4f"), 184)  # EvoTowerV2 block [184..252)
        self.assertEqual(struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f"), 252)  # Fusion block [252..280)
        self.assertEqual(struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f3I4f"), 280)  # v2.1 ext [280..288)
        self.assertEqual(struct.calcsize("<8sIIQQQQQQII32s16I4f13I4f3I4f2f"), 288)  # reserved [288..512)

        # Subprocess import check ensuring `vep_train.export_pvvep` does NOT import torch at top level
        scripts_dir = str(Path(__file__).resolve().parents[2])
        code = (
            "import sys; "
            f"sys.path.insert(0, {scripts_dir!r}); "
            "import vep_train.export_pvvep as ep; "
            "assert 'torch' not in sys.modules, 'torch imported at top level!'; "
            "assert hasattr(ep, 'MmapPvvep02Model') and hasattr(ep, 'numpy_infer_pvvep02_struct3d')"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=f"Zero-torch import failed: {res.stderr}")


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestPvvep02ExportAndParityTorch(unittest.TestCase):
    def _save_mock_s3d_checkpoint(
        self,
        path: Path,
        *,
        seed: int,
        hidden_dim: int = 32,
        num_layers: int = 2,
        k_neighbors: int = 16,
        partner_k_neighbors: int = 4,
        wrap_orig_mod: bool = False,
    ) -> dict:
        from vep_train.model_v2 import STRUCT3D_V2_MODEL_ARCH, Struct3dTowerV2, Struct3dTowerV2Config

        torch.manual_seed(seed)
        cfg = Struct3dTowerV2Config.for_hidden_dim(
            hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_neighbors,
            partner_k_neighbors=partner_k_neighbors,
        )
        model = Struct3dTowerV2(cfg)
        sd = {
            (f"_orig_mod.{k}" if wrap_orig_mod else k): v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        ema_sd = {k: (v * 0.95 + 0.015) for k, v in sd.items()}
        torch.save(
            {
                "model_arch": STRUCT3D_V2_MODEL_ARCH,
                "tower_kind": "struct3d",
                "epoch": 4,
                "global_step": 120,
                "weights_source": "ema",
                "model_config": cfg.to_dict(),
                "model_state_dict": sd,
                "ema_state_dict": ema_sd,
            },
            path,
        )
        return cfg.to_dict()

    def _save_mock_evo_checkpoint(
        self,
        path: Path,
        *,
        seed: int,
        hidden_dim: int = 32,
        num_layers: int = 2,
        k_neighbors: int = 16,
        use_pssm_skip: bool = True,
        use_pssm_blosum: bool = False,
        pssm_blosum_k: float = 16.0,
        use_js_shrink: bool = False,
        js_shrink_k: float = 64.0,
        use_clade_skip: bool = True,
        wrap_orig_mod: bool = False,
    ) -> dict:
        from vep_train.model_v2 import EVO_V2_MODEL_ARCH, EvoTowerV2, EvoTowerV2Config

        torch.manual_seed(seed)
        cfg = EvoTowerV2Config.for_hidden_dim(
            hidden_dim,
            num_layers=num_layers,
            k_neighbors=k_neighbors,
            use_pssm_skip=use_pssm_skip,
            use_pssm_blosum=use_pssm_blosum,
            pssm_blosum_k=pssm_blosum_k,
            use_js_shrink=use_js_shrink,
            js_shrink_k=js_shrink_k,
            use_clade_skip=use_clade_skip,
        )
        model = EvoTowerV2(cfg)
        # Non-zero shell logits and skip gate biases so both skips contribute measurably
        if model.pssm_shell_logits is not None:
            with torch.no_grad():
                model.pssm_shell_logits.copy_(torch.tensor([0.3, -0.2, 0.5], dtype=torch.float32))
        if model.clade_gate_fc2 is not None:
            with torch.no_grad():
                model.clade_gate_fc2.bias.copy_(torch.tensor([0.25, -0.35], dtype=torch.float32))
        sd = {
            (f"_orig_mod.{k}" if wrap_orig_mod else k): v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        ema_sd = {k: (v * 0.96 - 0.01) for k, v in sd.items()}
        torch.save(
            {
                "model_arch": EVO_V2_MODEL_ARCH,
                "tower_kind": "evo",
                "epoch": 5,
                "global_step": 150,
                "weights_source": "ema",
                "model_config": cfg.to_dict(),
                "model_state_dict": sd,
                "ema_state_dict": ema_sd,
            },
            path,
        )
        return cfg.to_dict()

    def test_paired_k1_k2_single_tower_and_corruption_rejection(self) -> None:
        """Tests PVVEP02 paired K=1, K=2, 3D-only, Evo-only (+/- skips), partner chains, and corruption checks."""
        import struct

        from vep_train.export_pvvep import (
            _build_synthetic_pvvep02_evo_sample,
            _build_synthetic_pvvep02_struct3d_sample,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s3d_1 = root / "s3d_1.pt"
            s3d_2 = root / "s3d_2.pt"
            evo_1 = root / "evo_1.pt"
            evo_2 = root / "evo_2.pt"
            evo_noskip = root / "evo_noskip.pt"

            s3d_cfg = self._save_mock_s3d_checkpoint(s3d_1, seed=11, wrap_orig_mod=True)
            self._save_mock_s3d_checkpoint(s3d_2, seed=22, wrap_orig_mod=False)
            evo_cfg = self._save_mock_evo_checkpoint(
                evo_1, seed=33, use_pssm_skip=True, use_clade_skip=True, wrap_orig_mod=True
            )
            self._save_mock_evo_checkpoint(
                evo_2, seed=44, use_pssm_skip=True, use_clade_skip=True, wrap_orig_mod=False
            )
            evo_noskip_cfg = self._save_mock_evo_checkpoint(
                evo_noskip, seed=55, use_pssm_skip=False, use_clade_skip=False, wrap_orig_mod=False
            )

            s3d_sample = _build_synthetic_pvvep02_struct3d_sample(s3d_cfg)
            self.assertGreater(s3d_sample.partner_len, 0)
            evo_sample = _build_synthetic_pvvep02_evo_sample(evo_cfg)

            # 1. Paired K=1 export with both Evo skips enabled + partner nodes + per_residue_convex
            out_p1 = root / "paired_k1.pvvep"
            meta_p1_path = root / "paired_k1_meta.json"
            meta_p1 = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_1],
                evo_checkpoints=[evo_1],
                out_path=out_p1,
                fusion_mode="per_residue_convex",
                fusion_weight=2.0,
                neff_ramp_k=8.0,
                verify_struct3d_samples=[s3d_sample],
                verify_evo_samples=[evo_sample],
                out_meta_json=meta_p1_path,
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta_p1["magic"], "PVVEP02")
            self.assertEqual(meta_p1["version"], PVVEP02_VERSION)
            self.assertEqual(
                meta_p1["flags"],
                PVVEP02_FLAG_HAS_STRUCT3D
                | PVVEP02_FLAG_HAS_EVO
                | PVVEP02_FLAG_EVO_USE_PSSM_SKIP
                | PVVEP02_FLAG_EVO_USE_CLADE_SKIP,
            )
            self.assertEqual(meta_p1["struct3d"]["num_members"], 1)
            self.assertEqual(meta_p1["struct3d"]["aux_heads_exported"], 0)
            self.assertEqual(meta_p1["evo"]["num_members"], 1)
            self.assertEqual(meta_p1["fusion"]["fusion_mode"], PVVEP02_FUSION_PER_RESIDUE_CONVEX)
            self.assertAlmostEqual(meta_p1["fusion"]["fusion_weight"], 2.0, places=6)
            self.assertAlmostEqual(meta_p1["fusion"]["neff_ramp_k"], 8.0, places=6)
            self.assertTrue(meta_p1["parity"]["passed"])
            self.assertLess(meta_p1["parity"]["overall_max_abs_diff"], 1.0e-4)
            self.assertTrue(meta_p1_path.is_file())

            with MmapPvvep02Model(out_p1) as mm:
                self.assertEqual(mm.header.s3d_payload_offset, PVVEP02_HEADER_BYTES)
                self.assertEqual(
                    mm.header.evo_payload_offset, PVVEP02_HEADER_BYTES + mm.header.s3d_member_stride_bytes
                )
                self.assertEqual(len(mm.struct3d_members), 1)
                self.assertEqual(len(mm.evo_members), 1)
                for member in mm.struct3d_members + mm.evo_members:
                    for tname, off in member.tensor_offsets.items():
                        self.assertFalse(tname.startswith("aux_"))
                        self.assertEqual(off % PVVEP02_ALIGN, 0)
                        self.assertFalse(member.tensors[tname].flags.owndata)
                self.assertIn("pssm_shell_logits", mm.evo_members[0].tensors)
                self.assertIn("clade_gate_fc1.weight", mm.evo_members[0].tensors)

                h3, j3, ind3, ins3 = numpy_infer_pvvep02_struct3d(mm, s3d_sample)
                self.assertEqual(h3.shape, (s3d_sample.query_len, 20))
                self.assertEqual(j3.shape, (s3d_sample.query_len, 16, 20, 20))
                self.assertEqual(ind3.shape, (s3d_sample.query_len, 4))
                self.assertEqual(ins3.shape, (s3d_sample.query_len, 20))
                self.assertLess(float(np.max(np.abs(h3.sum(axis=-1)))), 1.0e-5)

                he, je, inde, inse = numpy_infer_pvvep02_evo(mm, evo_sample)
                self.assertEqual(he.shape, (evo_sample.seq_len, 20))
                self.assertEqual(je.shape, (evo_sample.seq_len, 16, 20, 20))
                self.assertEqual(inde.shape, (evo_sample.seq_len, 4))
                self.assertEqual(inse.shape, (evo_sample.seq_len, 20))
                self.assertLess(float(np.max(np.abs(he.sum(axis=-1)))), 1.0e-5)

            # Confirm use_raw_weights=True selects raw weights distinct from EMA
            out_raw = root / "paired_k1_raw.pvvep"
            export_pvvep02_binary(
                struct3d_checkpoints=[s3d_1],
                evo_checkpoints=[evo_1],
                out_path=out_raw,
                use_raw_weights=True,
                verify_struct3d_samples=[s3d_sample],
                verify_evo_samples=[evo_sample],
                parity_tol=1.0e-4,
            )
            with MmapPvvep02Model(out_raw) as mm_raw:
                h3_raw, _, _, _ = numpy_infer_pvvep02_struct3d(mm_raw, s3d_sample)
                self.assertGreater(float(np.max(np.abs(h3_raw - h3))), 1.0e-3)

            # 2. Paired K=2 export with global fusion
            out_p2 = root / "paired_k2.pvvep"
            meta_p2 = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_1, s3d_2],
                evo_checkpoints=[evo_1, evo_2],
                out_path=out_p2,
                fusion_mode="global",
                fusion_weight=1.5,
                verify_struct3d_samples=[s3d_sample],
                verify_evo_samples=[evo_sample],
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta_p2["struct3d"]["num_members"], 2)
            self.assertEqual(meta_p2["evo"]["num_members"], 2)
            self.assertEqual(meta_p2["fusion"]["fusion_mode"], PVVEP02_FUSION_GLOBAL)
            self.assertLess(meta_p2["parity"]["overall_max_abs_diff"], 1.0e-4)

            # 3. 3D-only export
            out_3d = root / "only_3d.pvvep"
            meta_3d = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_1],
                evo_checkpoints=None,
                out_path=out_3d,
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta_3d["flags"], PVVEP02_FLAG_HAS_STRUCT3D)
            self.assertEqual(meta_3d["evo_payload_offset"], 0)
            self.assertEqual(meta_3d["evo_member_stride_bytes"], 0)
            self.assertLess(meta_3d["parity"]["overall_max_abs_diff"], 1.0e-4)
            with MmapPvvep02Model(out_3d) as mm_3d:
                self.assertEqual(len(mm_3d.evo_members), 0)
                with self.assertRaises(ValueError):
                    numpy_infer_pvvep02_evo(mm_3d, evo_sample)

            # 4. Evo-only exports (both skips ON and skips OFF)
            out_evo_on = root / "only_evo_on.pvvep"
            meta_evo_on = export_pvvep02_binary(
                struct3d_checkpoints=None,
                evo_checkpoints=[evo_1],
                out_path=out_evo_on,
                parity_tol=1.0e-4,
            )
            self.assertEqual(
                meta_evo_on["flags"],
                PVVEP02_FLAG_HAS_EVO | PVVEP02_FLAG_EVO_USE_PSSM_SKIP | PVVEP02_FLAG_EVO_USE_CLADE_SKIP,
            )
            self.assertEqual(meta_evo_on["s3d_payload_offset"], 0)
            self.assertEqual(meta_evo_on["s3d_member_stride_bytes"], 0)
            self.assertEqual(meta_evo_on["evo_payload_offset"], PVVEP02_HEADER_BYTES)
            self.assertLess(meta_evo_on["parity"]["overall_max_abs_diff"], 1.0e-4)
            with MmapPvvep02Model(out_evo_on) as mm_evo:
                self.assertEqual(len(mm_evo.struct3d_members), 0)
                with self.assertRaises(ValueError):
                    numpy_infer_pvvep02_struct3d(mm_evo, s3d_sample)

            out_evo_off = root / "only_evo_off.pvvep"
            meta_evo_off = export_pvvep02_binary(
                struct3d_checkpoints=None,
                evo_checkpoints=[evo_noskip],
                out_path=out_evo_off,
                verify_evo_samples=[_build_synthetic_pvvep02_evo_sample(evo_noskip_cfg)],
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta_evo_off["flags"], PVVEP02_FLAG_HAS_EVO)
            self.assertLess(meta_evo_off["parity"]["overall_max_abs_diff"], 1.0e-4)
            with MmapPvvep02Model(out_evo_off) as mm_off:
                self.assertNotIn("pssm_shell_logits", mm_off.evo_members[0].tensors)
                self.assertNotIn("clade_gate_fc1.weight", mm_off.evo_members[0].tensors)

            # 5. Architecture mismatch fails closed
            with self.assertRaises(ValueError):
                export_pvvep02_binary(struct3d_checkpoints=[evo_1], out_path=root / "bad_arch.pvvep")

            # 6. Fail-closed corruption rejection: header CRC, payload CRC, SHA-256, reserved bytes, tail pad, bad flag
            orig_bytes = out_p1.read_bytes()

            # 6a. Header bit flip -> header CRC mismatch
            b_hdr = bytearray(orig_bytes)
            b_hdr[120] ^= 0x01
            p_bad = root / "bad_hdr.pvvep"
            p_bad.write_bytes(b_hdr)
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # 6b. Payload bit flip -> payload CRC mismatch
            b_pay = bytearray(orig_bytes)
            b_pay[-17] ^= 0xFF
            p_bad.write_bytes(b_pay)
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # 6c. Payload modified with recomputed CRCs but stale SHA-256 -> SHA-256 mismatch
            b_sha = bytearray(orig_bytes)
            b_sha[-17] ^= 0x01
            new_pay_crc = crc32c(memoryview(b_sha)[PVVEP02_HEADER_BYTES:])
            struct.pack_into("<I", b_sha, 64, new_pay_crc)
            new_hdr_crc = crc32c(memoryview(b_sha)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(b_sha)[0:68]))
            struct.pack_into("<I", b_sha, 68, new_hdr_crc)
            p_bad.write_bytes(b_sha)
            with self.assertRaises(ValueError) as ctx:
                MmapPvvep02Model(p_bad)
            self.assertIn("SHA-256", str(ctx.exception))

            # 6d. Non-zero reserved byte with valid header CRC -> reserved rejection
            b_res = bytearray(orig_bytes)
            b_res[350] = 0x01
            new_hdr_crc = crc32c(memoryview(b_res)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(b_res)[0:68]))
            struct.pack_into("<I", b_res, 68, new_hdr_crc)
            p_bad.write_bytes(b_res)
            with self.assertRaises(ValueError) as ctx:
                MmapPvvep02Model(p_bad)
            self.assertIn("reserved", str(ctx.exception))

            # 6e. Unknown flag bit (bit 6) with valid header CRC -> flag rejection
            b_flg = bytearray(orig_bytes)
            old_flags = struct.unpack_from("<I", b_flg, 12)[0]
            struct.pack_into("<I", b_flg, 12, old_flags | (1 << 6))
            new_hdr_crc = crc32c(memoryview(b_flg)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(b_flg)[0:68]))
            struct.pack_into("<I", b_flg, 68, new_hdr_crc)
            p_bad.write_bytes(b_flg)
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # 6f. Non-zero 64B tail padding byte (pssm_shell_logits is 3 floats = 12B, bytes [12..64) are padding)
            import hashlib

            with MmapPvvep02Model(out_p1) as mm_check:
                pssm_off = mm_check.evo_members[0].tensor_offsets["pssm_shell_logits"]
            b_pad = bytearray(orig_bytes)
            b_pad[pssm_off + 20] = 0xAA  # inside 64B tail padding of 12B tensor
            pay_view = memoryview(b_pad)[PVVEP02_HEADER_BYTES:]
            struct.pack_into("<I", b_pad, 64, crc32c(pay_view))
            b_pad[72:104] = hashlib.sha256(pay_view).digest()
            struct.pack_into(
                "<I", b_pad, 68, crc32c(memoryview(b_pad)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(b_pad)[0:68]))
            )
            p_bad.write_bytes(b_pad)
            with self.assertRaises(ValueError) as ctx:
                MmapPvvep02Model(p_bad)
            self.assertIn("tail padding", str(ctx.exception))

    def test_pvvep02_v21_blosum_js_shrink_c3d_additive_parity_and_v20_compat(self) -> None:
        """Tests PVVEP02 v2.1 flags (0x10/0x20), fusion_mode=2, <1e-4 parity, fail-closed header checks, and v2.0 compat."""
        import os
        import struct

        from vep_train.export_pvvep import (
            _build_synthetic_pvvep02_evo_sample,
            _build_synthetic_pvvep02_struct3d_sample,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s3d_1 = root / "s3d_1.pt"
            evo_v20 = root / "evo_v20.pt"
            evo_v21 = root / "evo_v21.pt"

            s3d_cfg = self._save_mock_s3d_checkpoint(s3d_1, seed=101, wrap_orig_mod=True)
            evo_v20_cfg = self._save_mock_evo_checkpoint(
                evo_v20, seed=202, use_pssm_skip=True, use_clade_skip=True, wrap_orig_mod=False
            )
            evo_v21_cfg = self._save_mock_evo_checkpoint(
                evo_v21,
                seed=202,
                use_pssm_skip=True,
                use_pssm_blosum=True,
                pssm_blosum_k=16.0,
                use_js_shrink=True,
                js_shrink_k=64.0,
                use_clade_skip=True,
                wrap_orig_mod=True,
            )

            s3d_sample = _build_synthetic_pvvep02_struct3d_sample(s3d_cfg)
            evo_sample = _build_synthetic_pvvep02_evo_sample(evo_v21_cfg)
            # Also craft an orphan Evo sample (has_msa_col=0 everywhere -> neff_prot=0 -> J_ij==0)
            orphan_nf = evo_sample.node_feat.copy()
            orphan_nf[:, :113] = 0.0
            evo_orphan = replace(evo_sample, accession="synthetic_orphan_evo", has_msa=False, n_eff_full=0.0, node_feat=orphan_nf)

            out_v20 = root / "v20_model.pvvep"
            out_v21 = root / "v21_model.pvvep"

            meta_v20 = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_1],
                evo_checkpoints=[evo_v20],
                out_path=out_v20,
                fusion_mode="per_residue_convex",
                verify_struct3d_samples=[s3d_sample],
                verify_evo_samples=[evo_sample],
                parity_tol=1.0e-4,
            )
            meta_v21 = export_pvvep02_binary(
                struct3d_checkpoints=[s3d_1],
                evo_checkpoints=[evo_v21],
                out_path=out_v21,
                fusion_mode="c3d_gated_additive",
                fusion_weight=2.0,
                neff_ramp_k=8.0,
                verify_struct3d_samples=[s3d_sample],
                verify_evo_samples=[evo_sample, evo_orphan],
                parity_tol=1.0e-4,
            )

            # Exact v2.1 header metadata, flags (0x3F), fusion_mode (2), and +1,600 B stride delta
            self.assertEqual(
                meta_v21["flags"],
                PVVEP02_FLAG_HAS_STRUCT3D
                | PVVEP02_FLAG_HAS_EVO
                | PVVEP02_FLAG_EVO_USE_PSSM_SKIP
                | PVVEP02_FLAG_EVO_USE_CLADE_SKIP
                | PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM
                | PVVEP02_FLAG_EVO_USE_JS_SHRINK,
            )
            self.assertEqual(meta_v21["flags"], 0x3F)
            self.assertEqual(meta_v21["fusion"]["fusion_mode"], PVVEP02_FUSION_C3D_GATED_ADDITIVE)
            self.assertEqual(meta_v21["fusion"]["fusion_mode_name"], "c3d_gated_additive")
            self.assertAlmostEqual(meta_v21["evo"]["pssm_blosum_k"], 16.0, places=6)
            self.assertAlmostEqual(meta_v21["evo"]["js_shrink_k"], 64.0, places=6)
            self.assertEqual(
                meta_v21["evo_member_stride_bytes"] - meta_v20["evo_member_stride_bytes"],
                1600,
            )
            self.assertTrue(meta_v21["parity"]["passed"])
            self.assertLess(meta_v21["parity"]["overall_max_abs_diff"], 1.0e-4)

            # Verify v2.0 binary has exact zero bytes in [280..288) and reads back cleanly
            v20_raw = out_v20.read_bytes()
            self.assertEqual(v20_raw[280:288], b"\x00" * 8)
            with MmapPvvep02Model(out_v20) as mm20:
                self.assertEqual(mm20.header.flags, 0x0F)
                self.assertFalse(mm20.header.evo_use_pssm_blosum)
                self.assertFalse(mm20.header.evo_use_js_shrink)
                self.assertEqual(mm20.header.evo_pssm_blosum_k, 0.0)
                self.assertEqual(mm20.header.evo_js_shrink_k, 0.0)
                self.assertNotIn("pssm_blosum_logits", mm20.evo_members[0].tensors)

            # Verify v2.1 tensor placement right after pssm_gate_fc2.bias, 64B alignment, and orphan J_eff == 0
            with MmapPvvep02Model(out_v21) as mm21:
                self.assertTrue(mm21.header.evo_use_pssm_blosum)
                self.assertTrue(mm21.header.evo_use_js_shrink)
                evo_t = mm21.evo_members[0].tensors
                evo_o = mm21.evo_members[0].tensor_offsets
                self.assertIn("pssm_blosum_logits", evo_t)
                self.assertEqual(evo_t["pssm_blosum_logits"].shape, (20, 20))
                self.assertFalse(evo_t["pssm_blosum_logits"].flags.owndata)
                self.assertEqual(evo_o["pssm_blosum_logits"] % PVVEP02_ALIGN, 0)
                self.assertGreater(evo_o["pssm_blosum_logits"], evo_o["pssm_gate_fc2.bias"])
                self.assertLess(evo_o["pssm_blosum_logits"], evo_o["clade_gate_fc1.weight"])
                _, j_orp, _, _ = numpy_infer_pvvep02_evo(mm21, evo_orphan)
                self.assertEqual(float(np.max(np.abs(j_orp))), 0.0)

            # Fail-closed header checks on illegal v2.1 flag/k combinations
            v21_raw = out_v21.read_bytes()
            p_bad = root / "bad_v21.pvvep"

            def _write_mutated_hdr(src: bytes, mutator) -> None:
                buf = bytearray(src)
                mutator(buf)
                hdr_crc = crc32c(memoryview(buf)[72:PVVEP02_HEADER_BYTES], init=crc32c(memoryview(buf)[0:68]))
                struct.pack_into("<I", buf, 68, hdr_crc)
                p_bad.write_bytes(buf)

            # (a) FLAG_EVO_USE_PSSM_BLOSUM without FLAG_EVO_USE_PSSM_SKIP
            _write_mutated_hdr(v21_raw, lambda b: struct.pack_into("<I", b, 12, 0x3F & ~PVVEP02_FLAG_EVO_USE_PSSM_SKIP))
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # (b) FLAG_EVO_USE_PSSM_BLOSUM set with evo_pssm_blosum_k == 0.0
            _write_mutated_hdr(v21_raw, lambda b: struct.pack_into("<f", b, 280, 0.0))
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # (c) FLAG_EVO_USE_JS_SHRINK set with evo_js_shrink_k == -1.0
            _write_mutated_hdr(v21_raw, lambda b: struct.pack_into("<f", b, 284, -1.0))
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # (d) Non-zero evo_pssm_blosum_k on v2.0 binary where FLAG_EVO_USE_PSSM_BLOSUM is unset
            _write_mutated_hdr(v20_raw, lambda b: struct.pack_into("<f", b, 280, 16.0))
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # (e) Non-zero evo_js_shrink_k on v2.0 binary where FLAG_EVO_USE_JS_SHRINK is unset
            _write_mutated_hdr(v20_raw, lambda b: struct.pack_into("<f", b, 284, 64.0))
            with self.assertRaises(ValueError):
                MmapPvvep02Model(p_bad)

            # Optional external v2.0 binary compatibility check when env var provided
            compat_env = os.environ.get("PVVEP02_V20_COMPAT_BINARY")
            if compat_env and Path(compat_env).is_file():
                with MmapPvvep02Model(compat_env) as mm_ext:
                    self.assertEqual(mm_ext.header.version, PVVEP02_VERSION)
                    self.assertFalse(mm_ext.header.evo_use_pssm_blosum)
                    self.assertFalse(mm_ext.header.evo_use_js_shrink)
                    self.assertEqual(mm_ext.header.evo_pssm_blosum_k, 0.0)
                    self.assertEqual(mm_ext.header.evo_js_shrink_k, 0.0)


if __name__ == "__main__":
    unittest.main()
