# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gate 5: `torch.compile(dynamic=True)` 0-recompile/0-graph-break, `--profile`, and `--smoke-step`."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch._dynamo as dynamo
from torch._dynamo.utils import counters

from ..constants import AmpDtype, OptimizerKind, SchedulerKind, TowerKind
from ..data.batching import collate_evo_v6_packed, collate_struct3d_batch
from ..data.evo_features import build_evo_v6_sample_numpy
from ..data.shards import PvvshdCorpus
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT, build_struct3d_v4_sample_numpy
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from ..training.loop import TokenBatchConfig, TrainConfig, run_smoke_step, train_model
from ..training.optim import seed_everything
from ._synth_shards import write_synthetic_option_a_override, write_synthetic_pvvshd04_corpus


class TestCompileAndProfile(unittest.TestCase):
    def test_evo_v6_packed_compile_zero_recompiles_and_parity(self) -> None:
        seed_everything(101)
        with tempfile.TemporaryDirectory() as td:
            specs = [(f"E{i:04d}", 18 + 4 * i, 0, 200.0) for i in range(6)]
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", specs=specs, seed=77)
            cfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, dropout=0.0, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)
            with PvvshdCorpus(shd) as corp:
                smps = [build_evo_v6_sample_numpy(corp[i], is_training=False, k_neighbors=8, dropout_cfg=DEFAULT_MODALITY_DROPOUT, use_gauss_dca_skip=True, use_blosum_pca4_edge=True) for i in range(len(corp))]

            batches = [
                collate_evo_v6_packed([smps[0], smps[1]], pad_multiple=32),
                collate_evo_v6_packed([smps[2], smps[3], smps[4]], pad_multiple=32),
                collate_evo_v6_packed([smps[1], smps[5]], pad_multiple=32),
                collate_evo_v6_packed([smps[0], smps[2], smps[5]], pad_multiple=32),
                collate_evo_v6_packed([smps[3], smps[4]], pad_multiple=32),
            ]
            # Confirm distinct canonical edge counts `P` across batches.
            p_counts = {int(b["pair_u"].shape[0]) for b in batches}
            self.assertGreaterEqual(len(p_counts), 3)

            model = EvoTowerV6(cfg).eval()
            dynamo.reset()
            counters.clear()
            compiled = torch.compile(model, backend="aot_eager", dynamic=True)
            with torch.no_grad():
                for b in batches:
                    out_e = model(b)
                    out_c = compiled(b)
                    self.assertLess(float((out_e.h_i - out_c.h_i).abs().max().item()), 1.0e-5)
                    assert out_e.j_c_p is not None and out_c.j_c_p is not None
                    self.assertLess(float((out_e.j_c_p - out_c.j_c_p).abs().max().item()), 1.0e-5)
                    self.assertLess(float((out_e.indel_hmm_logits - out_c.indel_hmm_logits).abs().max().item()), 1.0e-5)
            self.assertEqual(counters["frames"]["total"], 1)
            self.assertEqual(counters["stats"]["unique_graphs"], 1)
            self.assertEqual(dict(counters["graph_break"]), {})

    def test_struct3d_v4_padded_compile_zero_recompiles_and_parity(self) -> None:
        seed_everything(102)
        with tempfile.TemporaryDirectory() as td:
            specs = [(f"S{i:04d}", 16 + 5 * i, 0, 200.0) for i in range(5)]
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", specs=specs, seed=88)
            cfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0)
            with PvvshdCorpus(shd) as corp:
                smps = [build_struct3d_v4_sample_numpy(corp[i], is_training=False, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8, dropout_cfg=DEFAULT_MODALITY_DROPOUT) for i in range(len(corp))]

            batches = [
                collate_struct3d_batch([smps[0], smps[1]]),
                collate_struct3d_batch([smps[0], smps[1], smps[2]]),
                collate_struct3d_batch([smps[0], smps[1], smps[2], smps[3]]),
                collate_struct3d_batch([smps[1], smps[4]]),
            ]
            shapes = {tuple(b["aa_u8"].shape) for b in batches}
            self.assertEqual(len(shapes), 4)

            model = Struct3dTowerV4(cfg).eval()
            dynamo.reset()
            counters.clear()
            compiled = torch.compile(model, backend="aot_eager", dynamic=True)
            with torch.no_grad():
                for b in batches:
                    out_e = model(b)
                    out_c = compiled(b)
                    self.assertLess(float((out_e.h_i - out_c.h_i).abs().max().item()), 1.0e-5)
                    assert out_e.j_ij is not None and out_c.j_ij is not None
                    self.assertLess(float((out_e.j_ij - out_c.j_ij).abs().max().item()), 1.0e-5)
            self.assertEqual(counters["frames"]["total"], 1)
            self.assertEqual(counters["stats"]["unique_graphs"], 1)
            self.assertEqual(dict(counters["graph_break"]), {})

    def test_profile_and_smoke_step_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd = write_synthetic_pvvshd04_corpus(root / "shards", seed=99)
            fo_json = write_synthetic_option_a_override(shd, root / "fold_override.json")

            # 1. --smoke-step --compile on EvoTowerV6 (pca4=True) and Struct3dTowerV4
            evo_cfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, dropout=0.0, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)
            t_evo = TrainConfig(
                tower_kind=TowerKind.EVO_V6, val_fold=1, epochs=1, num_workers=0, amp=AmpDtype.NONE,
                compile_model=True, optimizer_kind=OptimizerKind.MUON, scheduler_kind=SchedulerKind.WSD,
                batch=TokenBatchConfig(max_tokens=48, max_batch_size=2, eval_max_tokens=64),
                pack_tokens=True, pack_pad_multiple=32, fold_override=str(fo_json),
            )
            smoke_e = run_smoke_step(shards_dir=shd, model_cfg=evo_cfg, train_cfg=t_evo, device=torch.device("cpu"))
            self.assertTrue(smoke_e["step_finite"])
            self.assertEqual(smoke_e["smoke_batches_run"], 2)

            s3d_cfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0)
            t_s3d = TrainConfig(
                tower_kind=TowerKind.STRUCT3D_V4, val_fold=1, epochs=1, num_workers=0, amp=AmpDtype.NONE,
                compile_model=True, optimizer_kind=OptimizerKind.MUON, scheduler_kind=SchedulerKind.WSD,
                batch=TokenBatchConfig(max_tokens=48, max_batch_size=2, eval_max_tokens=64),
                fold_override=str(fo_json),
            )
            smoke_s = run_smoke_step(shards_dir=shd, model_cfg=s3d_cfg, train_cfg=t_s3d, device=torch.device("cpu"))
            self.assertTrue(smoke_s["step_finite"])

            # 2. 1-epoch --profile smoke train checking atomic trace + summary + non-empty CPU flame stacks
            out_dir = root / "prof_run"
            t_prof = TrainConfig(
                tower_kind=TowerKind.STRUCT3D_V4, val_fold=1, epochs=1, num_workers=0, amp=AmpDtype.NONE,
                compile_model=False, optimizer_kind=OptimizerKind.MUON, scheduler_kind=SchedulerKind.WSD,
                batch=TokenBatchConfig(max_tokens=48, max_batch_size=1, eval_max_tokens=64),
                fold_override=str(fo_json), profile_steps=2, save_snapshot_epochs=(1,),
            )
            summary = train_model(shards_dir=shd, out_dir=out_dir, model_cfg=s3d_cfg, train_cfg=t_prof, device=torch.device("cpu"))
            self.assertEqual(summary["epochs_completed"], 1)
            self.assertTrue((out_dir / "epoch_001.pt").is_file())
            self.assertTrue((out_dir / "profile_trace.json.gz").is_file())
            self.assertTrue((out_dir / "profile_summary.txt").is_file())
            self.assertTrue((out_dir / "profile_flame_cpu.stacks").is_file())
            with gzip.open(out_dir / "profile_trace.json.gz", "rt", encoding="utf-8") as fh:
                trace_obj = json.load(fh)
            self.assertIn("traceEvents", trace_obj)
            self.assertGreater(len((out_dir / "profile_flame_cpu.stacks").read_text(encoding="utf-8").strip()), 0)


if __name__ == "__main__":
    unittest.main()
