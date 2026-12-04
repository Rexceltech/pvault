# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & PyTorch-vs-NumPy parity tests for the zero-copy 64B-aligned PVVEP01 BLIS exporter."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vep_train.constants import ModalityRegime, PVVEP_ALIGN
from vep_train.dataset import PvvshdCorpus
from vep_train.export_pvvep import (
    MmapPvvepModel,
    blis_linear_numpy,
    export_pvvep_binary,
    numpy_infer_pvvep,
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


if __name__ == "__main__":
    unittest.main()
