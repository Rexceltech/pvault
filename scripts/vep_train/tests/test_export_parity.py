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


class TestPvvep06UnifiedMdiExportParity(unittest.TestCase):
    """PVVEP06 (`INV-V60-UNIFIED-SCALE-1` + `INV-V60-PARITY-3`) PyTorch<->NumPy & header parity tests."""

    def test_pvvep07_header_default_indel_mode_unified_mdi_roundtrip_and_fail_closed(self) -> None:
        import struct
        from vep_train.constants import (
            PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI,
            PVVEP07_INDEL_MODE_HYBRID_S2,
            PVVEP07_INDEL_MODE_PURE_POTTS,
            PVVEP07_INDEL_MODE_UNIFIED_MDI,
        )
        from vep_train.export_pvvep import (
            MmapPvvep07Model,
            Pvvep07Header,
            _parse_pvvep07_indel_mode,
            export_pvvep07_binary,
        )
        from vep_train.model_v2 import (
            STRUCT3D_V3_MODEL_ARCH,
            Struct3dTowerV3,
            Struct3dTowerV3Config,
        )

        self.assertEqual(PVVEP07_INDEL_MODE_PURE_POTTS, 0)
        self.assertEqual(PVVEP07_INDEL_MODE_HYBRID_S2, 1)
        self.assertEqual(PVVEP07_INDEL_MODE_UNIFIED_MDI, 2)
        self.assertEqual(PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI, 2)

        for raw_mode, expected in (
            (0, 0),
            (1, 1),
            (2, 2),
            ("0", 0),
            ("1", 1),
            ("2", 2),
            ("pure_potts", 0),
            ("pure-potts", 0),
            ("hybrid_s2", 1),
            ("hybrid", 1),
            ("unified_mdi", 2),
            ("unified-mdi", 2),
        ):
            self.assertEqual(_parse_pvvep07_indel_mode(raw_mode), expected)

        for bad_mode in (-1, 3, 99, True, "unknown_mode"):
            with self.assertRaises(ValueError):
                _parse_pvvep07_indel_mode(bad_mode)  # type: ignore[arg-type]

        torch.manual_seed(6001)
        s3d_cfg = Struct3dTowerV3Config.for_hidden_dim(
            hidden_dim=32, num_layers=1, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8
        )
        s3d_model = Struct3dTowerV3(s3d_cfg)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ckpt_p = td / "s3d_v3.pt"
            torch.save(
                {
                    "model_arch": STRUCT3D_V3_MODEL_ARCH,
                    "tower_kind": "struct3d",
                    "model_config": s3d_cfg.to_dict(),
                    "model_state_dict": s3d_model.state_dict(),
                    "ema_state_dict": s3d_model.state_dict(),
                },
                ckpt_p,
            )
            for mode_str, expected_u32 in (("pure_potts", 0), ("hybrid_s2", 1), ("unified_mdi", 2)):
                out_bin = td / f"model_{mode_str}.pvvep"
                meta = export_pvvep07_binary(
                    struct3d_checkpoints=[ckpt_p],
                    out_path=out_bin,
                    default_indel_mode=mode_str,
                    parity_tol=5.0e-5,
                )
                self.assertEqual(meta["default_indel_mode"], expected_u32)
                with MmapPvvep07Model(out_bin) as mm:
                    self.assertEqual(mm.header.default_indel_mode, expected_u32)
                    # Verify raw header bytes [356..360)
                    raw_hdr = out_bin.read_bytes()[:512]
                    (raw_u32,) = struct.unpack_from("<I", raw_hdr, 356)
                    self.assertEqual(raw_u32, expected_u32)

            # Corrupt [356..360) to 3 and verify fail-closed unpack
            bad_hdr = bytearray((td / "model_unified_mdi.pvvep").read_bytes()[:512])
            struct.pack_into("<I", bad_hdr, 356, 3)
            # Recompute header CRC so we specifically trigger the default_indel_mode check
            from vep_train.constants import crc32c

            hc = crc32c(bytes(bad_hdr[:68]) + bytes(bad_hdr[72:]))
            struct.pack_into("<I", bad_hdr, 68, hc)
            with self.assertRaisesRegex(ValueError, "default_indel_mode"):
                Pvvep07Header.unpack_and_validate(bytes(bad_hdr))

            # Round-trip fusion_indel_phys3d_alpha [360..364) & Potts temps [364..372) and verify fail-closed validation
            out_phys = td / "model_phys3d.pvvep"
            meta_phys = export_pvvep07_binary(
                struct3d_checkpoints=[ckpt_p],
                out_path=out_phys,
                default_indel_mode="unified_mdi",
                fusion_indel_phys3d_alpha=0.625,
                s3d_potts_temp=1.314,
                evo_potts_temp=2.255,
                parity_tol=5.0e-5,
            )
            self.assertAlmostEqual(meta_phys["fusion_indel_phys3d_alpha"], 0.625, places=6)
            self.assertAlmostEqual(meta_phys["s3d_potts_temp"], 1.314, places=5)
            self.assertAlmostEqual(meta_phys["evo_potts_temp"], 2.255, places=5)
            with MmapPvvep07Model(out_phys) as mm:
                self.assertAlmostEqual(mm.header.fusion_indel_phys3d_alpha, 0.625, places=6)
                self.assertAlmostEqual(mm.header.s3d_potts_temp, 1.314, places=5)
                self.assertAlmostEqual(mm.header.evo_potts_temp, 2.255, places=5)
                raw_hdr = out_phys.read_bytes()[:512]
                (raw_f32,) = struct.unpack_from("<f", raw_hdr, 360)
                (raw_t3,) = struct.unpack_from("<f", raw_hdr, 364)
                (raw_te,) = struct.unpack_from("<f", raw_hdr, 368)
                self.assertAlmostEqual(raw_f32, 0.625, places=6)
                self.assertAlmostEqual(raw_t3, 1.314, places=5)
                self.assertAlmostEqual(raw_te, 2.255, places=5)
                self.assertEqual(raw_hdr[372:512], b"\x00" * 140)

            for bad_alpha in (-0.1, 2.5, float("nan")):
                bad_hdr2 = bytearray(out_phys.read_bytes()[:512])
                struct.pack_into("<f", bad_hdr2, 360, bad_alpha)
                hc2 = crc32c(bytes(bad_hdr2[:68]) + bytes(bad_hdr2[72:]))
                struct.pack_into("<I", bad_hdr2, 68, hc2)
                with self.assertRaisesRegex(ValueError, "fusion_indel_phys3d_alpha"):
                    Pvvep07Header.unpack_and_validate(bytes(bad_hdr2))

    def test_unified_mdi_pytorch_vs_numpy_parity_and_edge_cases(self) -> None:
        import math
        from vep_train.export_pvvep import (
            numpy_fuse_pvvep07_multi_mutant,
            numpy_pvvep07_single_mutant_delta_e,
            score_pvvep07_fused_indel_edit_unified_mdi_numpy,
            score_pvvep07_indel_edit_numpy,
            score_pvvep07_indel_edit_unified_mdi_numpy,
        )
        from vep_train.model_v2 import (
            score_unified_mdi_deletion,
            score_unified_mdi_edit_span,
            score_unified_mdi_insertion,
        )

        rng = np.random.Generator(np.random.PCG64(20260601))
        seq_len, k, rank = 18, 6, 4
        h_i = rng.normal(0.0, 1.1, size=(seq_len, 20)).astype(np.float32)
        h_i -= h_i.mean(axis=-1, keepdims=True)
        j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
        edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
        slot_of: list[dict[int, int]] = [{} for _ in range(seq_len)]
        for i in range(seq_len):
            nbrs = [j for j in range(max(0, i - 3), min(seq_len, i + 4)) if j != i][:k]
            for s, j in enumerate(nbrs):
                nbr_idx[i, s] = j
                edge_mask[i, s] = True
                slot_of[i][j] = s
        for i in range(seq_len):
            for s in range(k):
                if edge_mask[i, s]:
                    j = int(nbr_idx[i, s])
                    if j > i and i in slot_of[j]:
                        m = rng.normal(0.0, 0.25, size=(20, 20)).astype(np.float32)
                        m -= m.mean(axis=-1, keepdims=True)
                        m -= m.mean(axis=-2, keepdims=True)
                        j_ij[i, s] = m
                        j_ij[j, slot_of[j][i]] = m.T

        hop_w = rng.normal(0.0, 0.35, size=(seq_len, 20, rank)).astype(np.float32)
        hop_w -= hop_w.mean(axis=1, keepdims=True)
        hop_g = rng.uniform(0.05, 0.4, size=(rank,)).astype(np.float32)
        hmm_l = rng.normal(0.0, 2.0, size=(seq_len, 4)).astype(np.float32)
        ins_l = rng.normal(0.0, 1.5, size=(seq_len, 20)).astype(np.float32)
        wt = rng.integers(0, 20, size=seq_len, dtype=np.int64)
        sw = rng.uniform(0.2, 1.0, size=seq_len).astype(np.float64)
        sigma = 2.15

        cond_np, de_np = numpy_pvvep07_single_mutant_delta_e(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
        )
        # Convert tensors
        h_t = torch.from_numpy(h_i)
        j_t = torch.from_numpy(j_ij)
        nbr_t = torch.from_numpy(nbr_idx)
        em_t = torch.from_numpy(edge_mask)
        hmm_t = torch.from_numpy(hmm_l)
        ins_t = torch.from_numpy(ins_l)
        wt_t = torch.from_numpy(wt)
        sw_t = torch.from_numpy(sw)
        hop_w_t = torch.from_numpy(hop_w)
        hop_g_t = torch.from_numpy(hop_g)
        cond_t = torch.from_numpy(cond_np)

        test_cases = [
            # WT no-op
            (3, 3, np.zeros(0, dtype=np.int64)),
            (4, 6, wt[4:6].copy()),
            # 1-site deletion (also verifies Hopfield internal correction vanishes!)
            (5, 6, np.zeros(0, dtype=np.int64)),
            # Multi-site deletion with Hopfield & internal J_ij
            (4, 9, np.zeros(0, dtype=np.int64)),
            # N-terminal deletion
            (0, 3, np.zeros(0, dtype=np.int64)),
            # C-terminal deletion (e == L guard)
            (seq_len - 3, seq_len, np.zeros(0, dtype=np.int64)),
            # Pure insertions: prefix=0, interior, C-terminal L, single & multi
            (0, 0, np.array([3], dtype=np.int64)),
            (7, 7, np.array([1, 14, 19], dtype=np.int64)),
            (seq_len, seq_len, np.array([5, 11], dtype=np.int64)),
            # Mixed delins (del_len != ins_len)
            (5, 8, np.array([2], dtype=np.int64)),
            (6, 7, np.array([4, 9, 17], dtype=np.int64)),
            # Equal-length replacement (multi-mutant Potts dispatch)
            (4, 7, np.array([(wt[4] + 1) % 20, wt[5], (wt[6] + 3) % 20], dtype=np.int64)),
        ]
        for ds0, de0, ins_arr in test_cases:
            np_val = score_pvvep07_indel_edit_unified_mdi_numpy(
                wt_aa=wt,
                del_start=ds0,
                del_end=de0,
                ins_aa=ins_arr,
                h_i=h_i,
                j_ij=j_ij,
                nbr_idx=nbr_idx,
                edge_mask=edge_mask,
                indel_hmm_logits=hmm_l,
                ins_aa_logits=ins_l,
                sigma=sigma,
                site_weights=sw,
                hopfield_w=hop_w,
                hopfield_gamma_eff=hop_g,
            )
            pt_val = float(
                score_unified_mdi_edit_span(
                    wt_aa=wt_t,
                    del_start=ds0,
                    del_end=de0,
                    ins_aa=ins_arr,
                    h_i=h_t,
                    j_ij=j_t,
                    nbr_idx=nbr_t,
                    edge_mask=em_t,
                    indel_hmm_logits=hmm_t,
                    ins_aa_logits=ins_t,
                    sigma=sigma,
                    site_weights=sw_t,
                    hopfield_w=hop_w_t,
                    hopfield_gamma_eff=hop_g_t,
                ).item()
            )
            self.assertTrue(math.isfinite(np_val) and math.isfinite(pt_val))
            self.assertLessEqual(
                abs(np_val - pt_val),
                5.0e-5,
                f"UnifiedMdi parity failed for ({ds0}, {de0}, {ins_arr.tolist()}): np={np_val} pt={pt_val}",
            )

        # Verify 1-site deletion Hopfield internal-span term vanishes identically
        del1_with_hop = float(
            score_unified_mdi_deletion(
                cond_t, j_t, nbr_t, em_t, hmm_t, wt_t, sigma, 5, 6,
                site_weights=sw_t, hopfield_w=hop_w_t, hopfield_gamma_eff=hop_g_t,
            ).item()
        )
        del1_no_hop_arg = float(
            score_unified_mdi_deletion(
                cond_t, j_t, nbr_t, em_t, hmm_t, wt_t, sigma, 5, 6,
                site_weights=sw_t, hopfield_w=None, hopfield_gamma_eff=None,
            ).item()
        )
        self.assertAlmostEqual(del1_with_hop, del1_no_hop_arg, places=12)

        # Verify delins == deletion + insertion identically in UnifiedMdi
        del_part = float(
            score_unified_mdi_deletion(
                cond_t, j_t, nbr_t, em_t, hmm_t, wt_t, sigma, 5, 8,
                site_weights=sw_t, hopfield_w=hop_w_t, hopfield_gamma_eff=hop_g_t,
            ).item()
        )
        ins_part = float(
            score_unified_mdi_insertion(
                cond_t, hmm_t, ins_t, wt_t, sigma, 5, np.array([2], dtype=np.int64), span_end=8, site_weights=sw_t
            ).item()
        )
        delins_tot = score_pvvep07_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=5, del_end=8, ins_aa=np.array([2], dtype=np.int64),
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma,
            site_weights=sw, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
        )
        self.assertAlmostEqual(delins_tot, del_part + ins_part, places=10)

        # Verify equal-length replacement dispatches directly to Potts multi-mutant (zero HMM gap penalty)
        eq_ins = np.array([(wt[4] + 2) % 20, (wt[5] + 5) % 20], dtype=np.int64)
        fused_single = (sw[:, None] * de_np / sigma).astype(np.float32)
        ref_mm = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=fused_single,
            wt_aa=wt,
            mutations=[(4, int(eq_ins[0])), (5, int(eq_ins[1]))],
            alpha_3d=np.zeros(seq_len, dtype=np.float64),
            beta_evo=sw,
            s3d_potts=None,
            evo_potts=(j_ij, nbr_idx, edge_mask, sigma, hop_w, hop_g),
        )
        got_eq = score_pvvep07_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=4, del_end=6, ins_aa=eq_ins,
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma,
            site_weights=sw, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
            register_sub_de=fused_single,
        )
        self.assertAlmostEqual(got_eq, ref_mm, places=10)

        # Edge cases: del_s >= del_e, w_i == 0, w_junc == 0, extreme logits ±50.0, non-canonical WT AA
        self.assertEqual(
            float(score_unified_mdi_deletion(cond_t, j_t, nbr_t, em_t, hmm_t, wt_t, sigma, 6, 6, site_weights=sw_t).item()),
            0.0,
        )
        self.assertEqual(
            float(score_unified_mdi_deletion(cond_t, j_t, nbr_t, em_t, hmm_t, wt_t, sigma, 8, 5, site_weights=sw_t).item()),
            0.0,
        )
        sw_zero = np.zeros(seq_len, dtype=np.float64)
        self.assertEqual(
            score_pvvep07_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=4, del_end=7, ins_aa=np.zeros(0, dtype=np.int64),
                h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma, site_weights=sw_zero,
            ),
            0.0,
        )
        self.assertEqual(
            score_pvvep07_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=4, del_end=4, ins_aa=np.array([1, 2], dtype=np.int64),
                h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma, site_weights=sw_zero,
            ),
            0.0,
        )
        hmm_ext = np.full((seq_len, 4), 50.0, dtype=np.float32)
        hmm_ext[:, 1] = -50.0
        hmm_ext[:, 2] = -50.0
        wt_noncanon = wt.copy()
        wt_noncanon[5] = 20
        for ds0, de0, ins_arr in ((4, 7, np.zeros(0, dtype=np.int64)), (5, 5, np.array([0, 3], dtype=np.int64))):
            v_np = score_pvvep07_indel_edit_unified_mdi_numpy(
                wt_aa=wt_noncanon, del_start=ds0, del_end=de0, ins_aa=ins_arr,
                h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
                indel_hmm_logits=hmm_ext, ins_aa_logits=ins_l, sigma=sigma,
                site_weights=sw, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
            )
            v_pt = float(
                score_unified_mdi_edit_span(
                    wt_aa=torch.from_numpy(wt_noncanon), del_start=ds0, del_end=de0, ins_aa=ins_arr,
                    h_i=h_t, j_ij=j_t, nbr_idx=nbr_t, edge_mask=em_t,
                    indel_hmm_logits=torch.from_numpy(hmm_ext), ins_aa_logits=ins_t, sigma=sigma,
                    site_weights=sw_t, hopfield_w=hop_w_t, hopfield_gamma_eff=hop_g_t,
                ).item()
            )
            self.assertTrue(math.isfinite(v_np) and math.isfinite(v_pt))
            self.assertLessEqual(abs(v_np - v_pt), 5.0e-5)

        # Fused 3-regime helper consistency: 3D+MSA == sum of weighted 3D + weighted Evo
        alpha_3d = rng.uniform(0.1, 0.9, size=seq_len).astype(np.float32)
        beta_evo = (1.0 - alpha_3d).astype(np.float32)
        tower_3d = {
            "cond_logits": cond_np, "j_ij": j_ij, "nbr_idx": nbr_idx, "edge_mask": edge_mask,
            "indel_hmm_logits": hmm_l, "ins_aa_logits": ins_l, "sigma": sigma,
        }
        tower_evo = {
            "cond_logits": cond_np, "j_ij": j_ij, "nbr_idx": nbr_idx, "edge_mask": edge_mask,
            "indel_hmm_logits": hmm_l, "ins_aa_logits": ins_l, "sigma": sigma,
            "hopfield_w": hop_w, "hopfield_gamma_eff": hop_g,
        }
        s_dual = score_pvvep07_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=4, del_end=7, ins_aa=np.array([8], dtype=np.int64),
            fused_single_de=fused_single, alpha_3d=alpha_3d, beta_evo=beta_evo,
            s3d_tower=tower_3d, evo_tower=tower_evo,
        )
        s_3d_part = score_pvvep07_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=4, del_end=7, ins_aa=np.array([8], dtype=np.int64),
            fused_single_de=fused_single, alpha_3d=alpha_3d, beta_evo=np.zeros_like(beta_evo),
            s3d_tower=tower_3d, evo_tower=None,
        )
        s_evo_part = score_pvvep07_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=4, del_end=7, ins_aa=np.array([8], dtype=np.int64),
            fused_single_de=fused_single, alpha_3d=np.zeros_like(alpha_3d), beta_evo=beta_evo,
            s3d_tower=None, evo_tower=tower_evo,
        )
        self.assertAlmostEqual(s_dual, s_3d_part + s_evo_part, places=10)

        # Legacy S2 scorer still returns finite value cleanly (untouched)
        s2_del = score_pvvep07_indel_edit_numpy(
            wt_aa=wt, del_start=4, del_end=7, ins_aa=np.zeros(0, dtype=np.int64),
            h_i=h_i, j_ij=j_ij, nbr_idx=nbr_idx, edge_mask=edge_mask,
            indel_hmm_logits=hmm_l, ins_aa_logits=ins_l, sigma=sigma,
            site_weights=sw, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
        )
        self.assertTrue(math.isfinite(s2_del))

    def test_fused_dual_tower_s2_no_double_counting_and_single_lme(self) -> None:
        import math
        from vep_train.export_pvvep import (
            _score_pvvep04_tower_deletion_span,
            _score_pvvep04_tower_insertion_span,
            numpy_fuse_pvvep07_multi_mutant,
            numpy_pvvep07_single_mutant_delta_e,
            score_pvvep07_fused_indel_edit_s2_numpy,
        )

        rng = np.random.Generator(np.random.PCG64(20260602))
        seq_len, k, rank = 16, 6, 4
        wt = rng.integers(0, 20, size=seq_len, dtype=np.int64)
        nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
        edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
        slot_of: list[dict[int, int]] = [{} for _ in range(seq_len)]
        for i in range(seq_len):
            nbrs = [j for j in range(max(0, i - 3), min(seq_len, i + 4)) if j != i][:k]
            for s, j in enumerate(nbrs):
                nbr_idx[i, s] = j
                edge_mask[i, s] = True
                slot_of[i][j] = s

        def _make_tower(seed_offset: int, with_hop: bool) -> dict[str, object]:
            r_loc = np.random.Generator(np.random.PCG64(20260610 + seed_offset))
            h_i = r_loc.normal(0.0, 1.2, size=(seq_len, 20)).astype(np.float32)
            h_i -= h_i.mean(axis=-1, keepdims=True)
            j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
            for i in range(seq_len):
                for s in range(k):
                    if edge_mask[i, s]:
                        j = int(nbr_idx[i, s])
                        if j > i and i in slot_of[j]:
                            m = r_loc.normal(0.0, 0.25, size=(20, 20)).astype(np.float32)
                            m -= m.mean(axis=-1, keepdims=True)
                            m -= m.mean(axis=-2, keepdims=True)
                            j_ij[i, s] = m
                            j_ij[j, slot_of[j][i]] = m.T
            hop_w = (r_loc.normal(0.0, 0.3, size=(seq_len, 20, rank)).astype(np.float32)) if with_hop else None
            if hop_w is not None:
                hop_w -= hop_w.mean(axis=1, keepdims=True)
            hop_g = r_loc.uniform(0.05, 0.35, size=(rank,)).astype(np.float32) if with_hop else None
            cond, de = numpy_pvvep07_single_mutant_delta_e(
                h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hop_w, hopfield_gamma_eff=hop_g
            )
            return {
                "h_i": h_i,
                "j_ij": j_ij,
                "nbr_idx": nbr_idx,
                "edge_mask": edge_mask,
                "indel_hmm_logits": r_loc.normal(0.0, 1.8, size=(seq_len, 4)).astype(np.float32),
                "ins_aa_logits": r_loc.normal(0.0, 1.4, size=(seq_len, 20)).astype(np.float32),
                "cond_logits": cond,
                "de": de,
                "sigma": 1.7 + 0.5 * seed_offset,
                "hopfield_w": hop_w,
                "hopfield_gamma_eff": hop_g,
            }

        t3d = _make_tower(0, with_hop=False)
        tevo = _make_tower(1, with_hop=True)
        alpha_3d = rng.uniform(0.2, 0.8, size=seq_len).astype(np.float32)
        beta_evo = (1.0 - alpha_3d).astype(np.float32)
        fused_single_de = (
            alpha_3d[:, None] * (t3d["de"] / float(t3d["sigma"]))  # type: ignore[operator]
            + beta_evo[:, None] * (tevo["de"] / float(tevo["sigma"]))  # type: ignore[operator]
        ).astype(np.float32)

        # 1. Equal-length replacement must match numpy_fuse_pvvep07_multi_mutant exactly (zero fused_single_de double-count!)
        eq_ins = np.array([(wt[4] + 2) % 20, (wt[5] + 5) % 20], dtype=np.int64)
        ref_eq = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=fused_single_de,
            wt_aa=wt,
            mutations=[(4, int(eq_ins[0])), (5, int(eq_ins[1]))],
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_potts=(t3d["j_ij"], t3d["nbr_idx"], t3d["edge_mask"], float(t3d["sigma"])),  # type: ignore[arg-type]
            evo_potts=(
                tevo["j_ij"], tevo["nbr_idx"], tevo["edge_mask"], float(tevo["sigma"]),
                tevo["hopfield_w"], tevo["hopfield_gamma_eff"],
            ),  # type: ignore[arg-type]
        )
        got_eq = score_pvvep07_fused_indel_edit_s2_numpy(
            wt_aa=wt,
            del_start=4,
            del_end=6,
            ins_aa=eq_ins,
            fused_single_de=fused_single_de,
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_tower=t3d,
            evo_tower=tevo,
            indel_reg_beta=0.5,
            indel_reg_half_win=3,
        )
        self.assertAlmostEqual(got_eq, ref_eq, places=12)

        # 2. Pure deletion with register shift: exact single LME over (s3d_del(delta) + evo_del(delta) + 1x sub_cost(delta))
        beta, radius = 0.5, 2
        ds0, de0 = 5, 7
        cands = []
        for delta in range(-radius, radius + 1):
            ds, de = ds0 + delta, de0 + delta
            if ds < 0 or de > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos, alt = ds0 + t, int(wt[de0 + t])
                    if int(wt[pos]) != alt:
                        sub_cost += float(fused_single_de[pos, alt])
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos, alt = de0 - k_sh + t, int(wt[ds0 - k_sh + t])
                    if int(wt[pos]) != alt:
                        sub_cost += float(fused_single_de[pos, alt])
            sc_3d = _score_pvvep04_tower_deletion_span(
                t3d["h_i"], t3d["j_ij"], t3d["nbr_idx"], t3d["edge_mask"], t3d["indel_hmm_logits"],  # type: ignore[arg-type]
                alpha_3d, wt, float(t3d["sigma"]), ds, de,  # type: ignore[arg-type]
            )
            sc_ev = _score_pvvep04_tower_deletion_span(
                tevo["h_i"], tevo["j_ij"], tevo["nbr_idx"], tevo["edge_mask"], tevo["indel_hmm_logits"],  # type: ignore[arg-type]
                beta_evo, wt, float(tevo["sigma"]), ds, de,  # type: ignore[arg-type]
                hopfield_w=tevo["hopfield_w"], hopfield_gamma_eff=tevo["hopfield_gamma_eff"],  # type: ignore[arg-type]
            )
            cands.append(sc_3d + sc_ev + sub_cost)
        arr = np.asarray(cands, dtype=np.float64)
        mx = float(np.max(beta * arr))
        ref_del = (mx + math.log(float(np.mean(np.exp(beta * arr - mx))))) / beta
        got_del = score_pvvep07_fused_indel_edit_s2_numpy(
            wt_aa=wt,
            del_start=ds0,
            del_end=de0,
            ins_aa=np.zeros(0, dtype=np.int64),
            fused_single_de=fused_single_de,
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_tower=t3d,
            evo_tower=tevo,
            indel_reg_beta=beta,
            indel_reg_half_win=radius,
        )
        self.assertAlmostEqual(got_del, ref_del, places=12)

        # 3. Pure insertion with register shift: exact single LME over (s3d_ins + evo_ins + 1x sub_cost)
        ins_arr = np.array([3, 11], dtype=np.int64)
        mut_seq = np.concatenate([wt[:ds0], ins_arr, wt[ds0:]], axis=0)
        cands_i = []
        for delta in range(-radius, radius + 1):
            p = ds0 + delta
            if p < 0 or p > seq_len:
                continue
            sub_cost = 0.0
            if delta > 0:
                for t in range(delta):
                    pos, alt = ds0 + t, int(mut_seq[ds0 + t])
                    if int(wt[pos]) != alt:
                        sub_cost += float(fused_single_de[pos, alt])
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos, alt = ds0 - k_sh + t, int(mut_seq[ds0 - k_sh + len(ins_arr) + t])
                    if int(wt[pos]) != alt:
                        sub_cost += float(fused_single_de[pos, alt])
            ins_sl = mut_seq[p : p + len(ins_arr)]
            sc_3d = _score_pvvep04_tower_insertion_span(
                t3d["cond_logits"], t3d["indel_hmm_logits"], t3d["ins_aa_logits"],  # type: ignore[arg-type]
                alpha_3d, wt, float(t3d["sigma"]), p, ins_sl,  # type: ignore[arg-type]
            )
            sc_ev = _score_pvvep04_tower_insertion_span(
                tevo["cond_logits"], tevo["indel_hmm_logits"], tevo["ins_aa_logits"],  # type: ignore[arg-type]
                beta_evo, wt, float(tevo["sigma"]), p, ins_sl,  # type: ignore[arg-type]
            )
            cands_i.append(sc_3d + sc_ev + sub_cost)
        arr_i = np.asarray(cands_i, dtype=np.float64)
        mx_i = float(np.max(beta * arr_i))
        ref_ins = (mx_i + math.log(float(np.mean(np.exp(beta * arr_i - mx_i))))) / beta
        got_ins = score_pvvep07_fused_indel_edit_s2_numpy(
            wt_aa=wt,
            del_start=ds0,
            del_end=ds0,
            ins_aa=ins_arr,
            fused_single_de=fused_single_de,
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_tower=t3d,
            evo_tower=tevo,
            indel_reg_beta=beta,
            indel_reg_half_win=radius,
        )
        self.assertAlmostEqual(got_ins, ref_ins, places=12)

    def test_unified_mdi_unsaturated_margin_shift_invariance_and_register_lme_parity(self) -> None:
        import math
        from vep_train.export_pvvep import (
            _score_pvvep07_tower_deletion_span_unified_mdi,
            _score_pvvep07_tower_insertion_span_unified_mdi,
            numpy_pvvep07_single_mutant_delta_e,
            score_pvvep07_fused_indel_edit_unified_mdi_numpy,
            score_pvvep07_indel_edit_unified_mdi_numpy,
        )
        from vep_train.model_v2 import (
            score_unified_mdi_deletion,
            score_unified_mdi_edit_span,
            score_unified_mdi_insertion,
        )

        rng = np.random.Generator(np.random.PCG64(20260609))
        seq_len, k, rank = 16, 6, 4
        wt = rng.integers(0, 20, size=seq_len, dtype=np.int64)
        nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
        edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
        slot_of: list[dict[int, int]] = [{} for _ in range(seq_len)]
        for i in range(seq_len):
            nbrs = [j for j in range(max(0, i - 3), min(seq_len, i + 4)) if j != i][:k]
            for s, j in enumerate(nbrs):
                nbr_idx[i, s] = j
                edge_mask[i, s] = True
                slot_of[i][j] = s

        # 1. Unsaturated margin (> ln(20) = 2.996) + constant-shift invariance + flat site == 0 margin
        cond = np.zeros((seq_len, 20), dtype=np.float32)
        j_zero = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        hmm_zero = np.zeros((seq_len, 4), dtype=np.float32)  # p=0.5 -> log(p/(1-p)) == 0
        ins_zero = np.zeros((seq_len, 20), dtype=np.float32)
        sw_ones = np.ones(seq_len, dtype=np.float64)
        # Put a strong buried core WT signal m_i = 8.0 >> ln(20) at site 5
        cond[5, :] = -8.0 / 19.0
        cond[5, wt[5]] = 8.0 * (19.0 / 20.0) - (8.0 / 19.0) * (1.0 - 19.0 / 20.0)
        # Exact margin at site 5 with sigma=1.0
        exact_m5 = float(cond[5, wt[5]] - np.mean(cond[5]))
        self.assertGreater(exact_m5, 7.0)  # strictly exceeds ln(20) ~= 2.996!

        del_s5 = _score_pvvep07_tower_deletion_span_unified_mdi(
            cond, j_zero, nbr_idx, edge_mask, hmm_zero, sw_ones, wt, 1.0, 5, 6
        )
        # Under 3-way simplex at hmm_zero: p_MM=p_MD=p_MI=1/3, p_DM=1/2 ->
        # open log(p_MD/p_MM)=0, trailing close log(p_DM/p_MM)=ln(1.5) -> score == ln(1.5) - m_5!
        close_at_zero = math.log(1.5)
        self.assertAlmostEqual(del_s5, close_at_zero - exact_m5, places=6)

        # Constant shift invariance (+12.5 to all 20 entries)
        cond_shifted = cond + np.float32(12.5)
        del_s5_shift = _score_pvvep07_tower_deletion_span_unified_mdi(
            cond_shifted, j_zero, nbr_idx, edge_mask, hmm_zero, sw_ones, wt, 1.0, 5, 6
        )
        self.assertAlmostEqual(del_s5, del_s5_shift, places=5)
        ins_s5 = _score_pvvep07_tower_insertion_span_unified_mdi(
            cond, hmm_zero, ins_zero, sw_ones, wt, 1.0, 6, np.array([0], dtype=np.int64)
        )
        ins_s5_shift = _score_pvvep07_tower_insertion_span_unified_mdi(
            cond_shifted, hmm_zero, ins_zero, sw_ones, wt, 1.0, 6, np.array([0], dtype=np.int64)
        )
        self.assertAlmostEqual(ins_s5, ins_s5_shift, places=12)

        # Flat site (site 3 is all-zero) -> margin == 0.0 -> del_s3 == ln(1.5) (trailing D->M close)
        del_s3 = _score_pvvep07_tower_deletion_span_unified_mdi(
            cond, j_zero, nbr_idx, edge_mask, hmm_zero, sw_ones, wt, 1.0, 3, 4
        )
        self.assertAlmostEqual(del_s3, close_at_zero, places=12)

        # 2. Register-shift Boltzmann LME parity: PyTorch vs NumPy (single tower) + Fused dual-tower manual LME
        def _make_tower(seed_off: int, with_hop: bool) -> dict[str, object]:
            rl = np.random.Generator(np.random.PCG64(20260630 + seed_off))
            h_i = rl.normal(0.0, 1.3, size=(seq_len, 20)).astype(np.float32)
            h_i -= h_i.mean(axis=-1, keepdims=True)
            j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
            for i in range(seq_len):
                for s in range(k):
                    if edge_mask[i, s]:
                        j = int(nbr_idx[i, s])
                        if j > i and i in slot_of[j]:
                            m = rl.normal(0.0, 0.25, size=(20, 20)).astype(np.float32)
                            m -= m.mean(axis=-1, keepdims=True)
                            m -= m.mean(axis=-2, keepdims=True)
                            j_ij[i, s] = m
                            j_ij[j, slot_of[j][i]] = m.T
            hw = rl.normal(0.0, 0.3, size=(seq_len, 20, rank)).astype(np.float32) if with_hop else None
            if hw is not None:
                hw -= hw.mean(axis=1, keepdims=True)
            hg = rl.uniform(0.05, 0.35, size=(rank,)).astype(np.float32) if with_hop else None
            c_l, de_l = numpy_pvvep07_single_mutant_delta_e(
                h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hw, hopfield_gamma_eff=hg
            )
            return {
                "h_i": h_i,
                "j_ij": j_ij,
                "nbr_idx": nbr_idx,
                "edge_mask": edge_mask,
                "indel_hmm_logits": rl.normal(0.0, 1.8, size=(seq_len, 4)).astype(np.float32),
                "ins_aa_logits": rl.normal(0.0, 1.4, size=(seq_len, 20)).astype(np.float32),
                "cond_logits": c_l,
                "de": de_l,
                "sigma": 1.6 + 0.4 * seed_off,
                "hopfield_w": hw,
                "hopfield_gamma_eff": hg,
            }

        t3d = _make_tower(0, with_hop=False)
        tevo = _make_tower(1, with_hop=True)
        alpha_3d = rng.uniform(0.2, 0.8, size=seq_len).astype(np.float32)
        beta_evo = (1.0 - alpha_3d).astype(np.float32)
        fused_de = (
            alpha_3d[:, None] * (t3d["de"] / float(t3d["sigma"]))  # type: ignore[operator]
            + beta_evo[:, None] * (tevo["de"] / float(tevo["sigma"]))  # type: ignore[operator]
        ).astype(np.float32)

        # Single-tower PyTorch vs NumPy with indel_reg_half_win=3
        for ds0, de0, ins_a in (
            (5, 7, np.zeros(0, dtype=np.int64)),
            (6, 6, np.array([2, 14], dtype=np.int64)),
            (5, 8, np.array([4], dtype=np.int64)),  # mixed delins stays unshifted
        ):
            v_np = score_pvvep07_indel_edit_unified_mdi_numpy(
                wt_aa=wt, del_start=ds0, del_end=de0, ins_aa=ins_a,
                h_i=tevo["h_i"], j_ij=tevo["j_ij"], nbr_idx=nbr_idx, edge_mask=edge_mask,  # type: ignore[arg-type]
                indel_hmm_logits=tevo["indel_hmm_logits"], ins_aa_logits=tevo["ins_aa_logits"],  # type: ignore[arg-type]
                sigma=float(tevo["sigma"]), site_weights=beta_evo,  # type: ignore[arg-type]
                hopfield_w=tevo["hopfield_w"], hopfield_gamma_eff=tevo["hopfield_gamma_eff"],  # type: ignore[arg-type]
                register_sub_de=fused_de, indel_reg_beta=0.5, indel_reg_half_win=3,
            )
            v_pt = float(
                score_unified_mdi_edit_span(
                    wt_aa=torch.from_numpy(wt), del_start=ds0, del_end=de0, ins_aa=ins_a,
                    h_i=torch.from_numpy(tevo["h_i"]), j_ij=torch.from_numpy(tevo["j_ij"]),  # type: ignore[arg-type]
                    nbr_idx=torch.from_numpy(nbr_idx), edge_mask=torch.from_numpy(edge_mask),
                    indel_hmm_logits=torch.from_numpy(tevo["indel_hmm_logits"]),  # type: ignore[arg-type]
                    ins_aa_logits=torch.from_numpy(tevo["ins_aa_logits"]),  # type: ignore[arg-type]
                    sigma=float(tevo["sigma"]), site_weights=torch.from_numpy(beta_evo),  # type: ignore[arg-type]
                    hopfield_w=torch.from_numpy(tevo["hopfield_w"]),  # type: ignore[arg-type]
                    hopfield_gamma_eff=torch.from_numpy(tevo["hopfield_gamma_eff"]),  # type: ignore[arg-type]
                    register_sub_de=torch.from_numpy(fused_de), indel_reg_beta=0.5, indel_reg_half_win=3,
                ).item()
            )
            self.assertLessEqual(abs(v_np - v_pt), 5.0e-5)

        # Dual-tower fused UnifiedMdi pure deletion with half_win=2 vs explicit physical-nat beta=1.0 LME
        from vep_train.indel_math import (
            fused_sigma_cal_ref_nats_numpy,
            score_tower_deletion_span_unified_mdi_nats_numpy,
        )

        radius = 2
        ds0, de0 = 5, 7
        sig_cal_ref = fused_sigma_cal_ref_nats_numpy(
            {
                "alpha_3d": alpha_3d,
                "beta_evo": beta_evo,
                "sigma_3d": float(t3d["sigma"]),  # type: ignore[arg-type]
                "sigma_evo": float(tevo["sigma"]),  # type: ignore[arg-type]
            }
        )
        c3_mat = np.asarray(t3d["cond_logits"], dtype=np.float64)
        ce_mat = np.asarray(tevo["cond_logits"], dtype=np.float64)
        cands_nats = []
        for delta in range(-radius, radius + 1):
            ds, de = ds0 + delta, de0 + delta
            if ds < 0 or de > seq_len:
                continue
            sub_c = 0.0
            if delta > 0:
                for t in range(delta):
                    pos, alt = ds0 + t, int(wt[de0 + t])
                    if int(wt[pos]) != alt:
                        sub_c += float(alpha_3d[pos]) * (c3_mat[pos, alt] - c3_mat[pos, int(wt[pos])])
                        sub_c += float(beta_evo[pos]) * (ce_mat[pos, alt] - ce_mat[pos, int(wt[pos])])
            elif delta < 0:
                k_sh = -delta
                for t in range(k_sh):
                    pos, alt = de0 - k_sh + t, int(wt[ds0 - k_sh + t])
                    if int(wt[pos]) != alt:
                        sub_c += float(alpha_3d[pos]) * (c3_mat[pos, alt] - c3_mat[pos, int(wt[pos])])
                        sub_c += float(beta_evo[pos]) * (ce_mat[pos, alt] - ce_mat[pos, int(wt[pos])])
            sc3 = score_tower_deletion_span_unified_mdi_nats_numpy(
                t3d["cond_logits"], t3d["j_ij"], nbr_idx, edge_mask, t3d["indel_hmm_logits"],  # type: ignore[arg-type]
                alpha_3d, wt, ds, de,  # type: ignore[arg-type]
            )
            sce = score_tower_deletion_span_unified_mdi_nats_numpy(
                tevo["cond_logits"], tevo["j_ij"], nbr_idx, edge_mask, tevo["indel_hmm_logits"],  # type: ignore[arg-type]
                beta_evo, wt, ds, de,  # type: ignore[arg-type]
                hopfield_w=tevo["hopfield_w"], hopfield_gamma_eff=tevo["hopfield_gamma_eff"],  # type: ignore[arg-type]
            )
            cands_nats.append(sc3 + sce + sub_c)
        arr = np.asarray(cands_nats, dtype=np.float64)
        mx = float(np.max(arr))
        ref_fused_del = (mx + math.log(float(np.mean(np.exp(arr - mx))))) / sig_cal_ref
        got_fused_del = score_pvvep07_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=ds0, del_end=de0, ins_aa=np.zeros(0, dtype=np.int64),
            fused_single_de=fused_de, alpha_3d=alpha_3d, beta_evo=beta_evo,
            s3d_tower=t3d, evo_tower=tevo, indel_reg_beta=0.5, indel_reg_half_win=radius,
        )
        self.assertAlmostEqual(got_fused_del, ref_fused_del, places=12)

        # half_win == 0 matches exact unshifted sum of both towers / sigma_cal_ref
        got_unshifted = score_pvvep07_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt, del_start=ds0, del_end=de0, ins_aa=np.zeros(0, dtype=np.int64),
            fused_single_de=fused_de, alpha_3d=alpha_3d, beta_evo=beta_evo,
            s3d_tower=t3d, evo_tower=tevo, indel_reg_beta=0.5, indel_reg_half_win=0,
        )
        self.assertAlmostEqual(got_unshifted, cands_nats[radius] / sig_cal_ref, places=12)

    def test_inv_w1_potts_state_1_pillar_nn_scale_multi_mutant_and_equal_len_indel_parity(self) -> None:
        from vep_train.export_pvvep import (
            numpy_fuse_pvvep07_multi_mutant,
            numpy_pvvep07_fuse_towers,
            numpy_pvvep07_single_mutant_delta_e,
            score_pvvep07_fused_indel_edit_s2_numpy,
            score_pvvep07_fused_indel_edit_unified_mdi_numpy,
        )

        seq_len, k = 16, 2
        wt = np.arange(seq_len, dtype=np.int64) % 20
        m2 = (int(wt[2]) + 1) % 20
        m3 = (int(wt[3]) + 2) % 20
        w2, w3 = int(wt[2]), int(wt[3])

        nbr_idx = np.zeros((seq_len, k), dtype=np.int64)
        edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
        nbr_idx[2, 0] = 3
        edge_mask[2, 0] = True
        nbr_idx[3, 0] = 2
        edge_mask[3, 0] = True

        def _make_comp_tower(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            h_i = np.zeros((seq_len, 20), dtype=np.float32)
            for i in range(seq_len):
                for a in range(20):
                    h_i[i, a] = 0.5 * scale if a == int(wt[i]) else -0.3 * scale * (((i + a) % 5) + 1)
            h_i[2, w2] = 0.0
            h_i[2, m2] = -2.0 * scale
            h_i[3, w3] = 0.0
            h_i[3, m3] = -2.0 * scale
            j_ij = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
            j_ij[2, 0, m2, m3] = 4.0 * scale
            j_ij[3, 0, m3, m2] = 4.0 * scale
            cond, de = numpy_pvvep07_single_mutant_delta_e(h_i, j_ij, nbr_idx, edge_mask, wt)
            return h_i, j_ij, cond, de

        h3, j3, c3, de3 = _make_comp_tower(1.0)
        he, je, ce, dee = _make_comp_tower(1.5)

        phys_ddg = np.zeros((seq_len, 20), dtype=np.float32)
        prod_gemme = np.zeros((seq_len, 20), dtype=np.float32)
        for i in range(seq_len):
            for a in range(20):
                if a == int(wt[i]) or (i == 2 and a == m2) or (i == 3 and a == m3):
                    continue
                phys_ddg[i, a] = -0.4 * (((i * 3 + a) % 7) + 1)
                prod_gemme[i, a] = -0.6 * (((i * 5 + a) % 9) + 1)

        c_3d = np.ones((seq_len,), dtype=np.float32)
        cm = np.ones((seq_len,), dtype=np.bool_)
        hmc = np.ones((seq_len,), dtype=np.bool_)
        shell_cons = np.full((seq_len,), 0.65, dtype=np.float32)

        fus = numpy_pvvep07_fuse_towers(
            de_3d=de3,
            de_evo=dee,
            c_3d=c_3d,
            coord_mask=cm,
            phys_ddg=phys_ddg,
            shell_cons=shell_cons,
            has_msa_col=hmc,
            prod_gemme_delta_e=prod_gemme,
            neff=128.0,
            fusion_phys_ddg_alpha=0.25,
            fusion_gemme_alpha_max=0.55,
            fusion_gemme_neff_mid=16.0,
            fusion_gemme_gap_power=0.0,
        )
        p3_scale = fus["pillar_3d_nn_scale"]
        pe_scale = fus["pillar_evo_nn_scale"]
        self.assertEqual(p3_scale.shape, (seq_len,))
        self.assertEqual(pe_scale.shape, (seq_len,))
        self.assertLess(float(p3_scale[2]), 0.95)
        self.assertLess(float(pe_scale[2]), 0.95)

        # Compensatory double mutant (true Potts ΔE = 0) MUST evaluate to 0.0 (<= 1e-5)
        # in direct multi-mutant scoring AND both equal-length indel edit scorers!
        mm_val = numpy_fuse_pvvep07_multi_mutant(
            fused_single_de=fus["fused_single_de"],
            wt_aa=wt,
            mutations=[(2, m2), (3, m3)],
            alpha_3d=fus["alpha_3d"],
            beta_evo=fus["beta_evo"],
            s3d_potts=(j3, nbr_idx, edge_mask, float(fus["sigma_3d"])),
            evo_potts=(je, nbr_idx, edge_mask, float(fus["sigma_evo"]), None, None),
            pillar_3d_nn_scale=p3_scale,
            pillar_evo_nn_scale=pe_scale,
        )
        self.assertLessEqual(abs(mm_val), 1.0e-5)

        t3d = {
            "h_i": h3,
            "j_ij": j3,
            "nbr_idx": nbr_idx,
            "edge_mask": edge_mask,
            "indel_hmm_logits": np.zeros((seq_len, 4), dtype=np.float32),
            "ins_aa_logits": np.zeros((seq_len, 20), dtype=np.float32),
            "cond_logits": c3,
            "sigma": float(fus["sigma_3d"]),
            "pillar_nn_scale": p3_scale,
        }
        tevo = {
            "h_i": he,
            "j_ij": je,
            "nbr_idx": nbr_idx,
            "edge_mask": edge_mask,
            "indel_hmm_logits": np.zeros((seq_len, 4), dtype=np.float32),
            "ins_aa_logits": np.zeros((seq_len, 20), dtype=np.float32),
            "cond_logits": ce,
            "sigma": float(fus["sigma_evo"]),
            "pillar_nn_scale": pe_scale,
        }
        eq_ins = np.array([m2, m3], dtype=np.int64)
        mdi_eq = score_pvvep07_fused_indel_edit_unified_mdi_numpy(
            wt_aa=wt,
            del_start=2,
            del_end=4,
            ins_aa=eq_ins,
            fused_single_de=fus["fused_single_de"],
            alpha_3d=fus["alpha_3d"],
            beta_evo=fus["beta_evo"],
            s3d_tower=t3d,
            evo_tower=tevo,
        )
        s2_eq = score_pvvep07_fused_indel_edit_s2_numpy(
            wt_aa=wt,
            del_start=2,
            del_end=4,
            ins_aa=eq_ins,
            fused_single_de=fus["fused_single_de"],
            alpha_3d=fus["alpha_3d"],
            beta_evo=fus["beta_evo"],
            s3d_tower=t3d,
            evo_tower=tevo,
        )
        self.assertLessEqual(abs(mdi_eq), 1.0e-5)
        self.assertLessEqual(abs(s2_eq), 1.0e-5)
        self.assertAlmostEqual(mdi_eq, mm_val, places=10)
        self.assertAlmostEqual(s2_eq, mm_val, places=10)


if __name__ == "__main__":
    unittest.main()
