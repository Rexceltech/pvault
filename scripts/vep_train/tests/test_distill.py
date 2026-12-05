# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & end-to-end tests for online ensemble-to-student distillation (`distill.py`)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from vep_train.constants import ModalityRegime, PVVEP_MAX_MEMBERS
from vep_train.dataset import PvvshdCorpus
from vep_train.export_pvvep import export_pvvep_binary
from vep_train.features import DualGraphConfig, ModalityDropoutConfig, TokenBatchConfig, build_compact_sample_numpy
from vep_train.tests.test_dataset import _write_synthetic_shard
from vep_train.tests.test_model_and_losses import _make_helix_coords

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TestDistillZeroTorchIsolation(unittest.TestCase):
    def test_zero_torch_modules_remain_isolated(self) -> None:
        """Adding distill.py must never introduce top-level `import torch` in zero-PyTorch modules."""
        scripts_dir = str(Path(__file__).resolve().parents[2])
        code = (
            "import sys\n"
            "import vep_train\n"
            "import vep_train.constants\n"
            "import vep_train.dataset\n"
            "import vep_train.features\n"
            "import vep_train.verify_shards\n"
            "import vep_train.export_pvvep\n"
            "import vep_train.eval_disjoint_dev\n"
            "assert 'torch' not in sys.modules, f'Unexpected torch import: {list(sys.modules)}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": scripts_dir, "PATH": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestDistillTorch(unittest.TestCase):
    def _save_teacher_checkpoint(
        self,
        path: Path,
        *,
        seed: int,
        hidden_dim: int = 32,
        num_layers: int = 1,
        k_neighbors: int = 16,
        wrap_orig_mod: bool = False,
        corrupt_nan: bool = False,
    ) -> None:
        from vep_train.model import VepModelConfig, VepPottsGnn

        torch.manual_seed(seed)
        cfg = VepModelConfig.for_hidden_dim(hidden_dim, num_layers=num_layers, k_neighbors=k_neighbors)
        model = VepPottsGnn(cfg)
        raw_sd = {
            (f"_orig_mod.{k}" if wrap_orig_mod else k): v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        # Make EMA visibly distinct from raw to confirm EMA authority is loaded
        ema_sd = {k: (v * 0.95 + 0.02) for k, v in raw_sd.items()}
        if corrupt_nan:
            first_k = next(k for k in ema_sd if "head_h.weight" in k)
            ema_sd[first_k] = ema_sd[first_k].clone()
            ema_sd[first_k].view(-1)[0] = float("nan")
        torch.save(
            {
                "epoch": 5,
                "global_step": 50,
                "weights_source": "ema",
                "model_config": cfg.to_dict(),
                "model_state_dict": raw_sd,
                "ema_state_dict": ema_sd,
            },
            path,
        )

    def _build_corpus_and_batch(self, root: Path, fold_ids: list[int], k_neighbors: int = 16) -> tuple[Path, dict]:
        from vep_train.features import collate_vep_batch

        shard_dir = root / "shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        entry = _write_synthetic_shard(shard_dir, "shard_000.pvvshd", fold_ids)
        manifest = {"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}
        (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        gcfg = DualGraphConfig.for_k(k_neighbors=k_neighbors)
        samples = []
        regimes = (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY, ModalityRegime.MSA_ONLY)
        with PvvshdCorpus(shard_dir) as corpus:
            for idx in range(min(3, len(corpus))):
                s_raw = replace(corpus[idx], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=10 + idx))
                samples.append(
                    build_compact_sample_numpy(
                        s_raw,
                        is_training=False,
                        forced_regime=regimes[idx % len(regimes)],
                        graph_cfg=gcfg,
                    )
                )
            del s_raw
        batch = collate_vep_batch(samples)
        return shard_dir, batch

    def test_teacher_ensemble_averaging_preserves_potts_gauges(self) -> None:
        """INV-VEP-DISTILL-GAUGE-1: Mean of 3 EMA teachers preserves zero-sum h_i and reciprocal double-centered J_ij."""
        from vep_train.distill import compute_teacher_ensemble_targets, load_frozen_teacher_ensemble
        from vep_train.model import VepModelConfig

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, batch = self._build_corpus_and_batch(root, [0, 0, 1], k_neighbors=16)

            ckpts = [root / f"teacher_{i}.pt" for i in range(3)]
            for idx, cp in enumerate(ckpts):
                self._save_teacher_checkpoint(
                    cp,
                    seed=100 + idx,
                    hidden_dim=32,
                    num_layers=1,
                    k_neighbors=16,
                    wrap_orig_mod=(idx == 0),
                )

            student_cfg = VepModelConfig.for_hidden_dim(48, num_layers=2, k_neighbors=16)
            teachers, provs = load_frozen_teacher_ensemble(
                ckpts, student_cfg, device=torch.device("cpu"), compile_model=False
            )
            self.assertEqual(len(teachers), 3)
            self.assertEqual(len(provs), 3)
            for t in teachers:
                self.assertFalse(t.training)
                for p in t.parameters():
                    self.assertFalse(p.requires_grad)

            targets = compute_teacher_ensemble_targets(
                teachers, batch, device=torch.device("cpu"), amp_enabled=False
            )
            self.assertEqual(targets.h_i.dtype, torch.float32)
            self.assertEqual(targets.J_ij.dtype, torch.float32)
            self.assertEqual(targets.indel_logits.dtype, torch.float32)

            # Verify exact agreement with manual per-teacher fp32 average
            with torch.no_grad():
                outs = [t(batch, return_aux=False) for t in teachers]
                ref_h = sum(o.h_i.to(torch.float32) for o in outs) / 3.0
                ref_j = sum(o.J_ij.to(torch.float32) for o in outs) / 3.0
                ref_ind = sum(o.indel_logits.to(torch.float32) for o in outs) / 3.0
            self.assertLess(float((targets.h_i - ref_h).abs().max().item()), 1.0e-6)
            self.assertLess(float((targets.J_ij - ref_j).abs().max().item()), 1.0e-6)
            self.assertLess(float((targets.indel_logits - ref_ind).abs().max().item()), 1.0e-6)

            # Zero-sum site fields h_i
            h_sum_err = float(targets.h_i.sum(dim=-1).abs().max().item())
            self.assertLess(h_sum_err, 1.0e-6)

            # Double-centered zero-sum couplings J_ij along both AA axes
            j_row_err = float(targets.J_ij.sum(dim=-1).abs().max().item())
            j_col_err = float(targets.J_ij.sum(dim=-2).abs().max().item())
            self.assertLess(j_row_err, 1.0e-6)
            self.assertLess(j_col_err, 1.0e-6)

            # Exact reciprocal symmetry J_ij(a, b) == J_ji(b, a) and zero on non-reciprocal edges
            nbr_idx = batch["nbr_idx"]
            edge_mask = batch["edge_mask"]
            rev_slot = batch["rev_edge_slot"]
            recip = edge_mask & (rev_slot >= 0)
            bsz, seq_len, k = nbr_idx.shape
            b_idx = torch.arange(bsz, dtype=torch.long)[:, None, None]
            safe_j = torch.where(recip, nbr_idx, torch.zeros_like(nbr_idx))
            safe_rev = torch.where(recip, rev_slot, torch.zeros_like(rev_slot))
            j_rev = targets.J_ij[b_idx, safe_j, safe_rev]
            sym_err = float(((targets.J_ij - j_rev.transpose(-1, -2)) * recip[..., None, None].float()).abs().max().item())
            self.assertLess(sym_err, 1.0e-6)

            non_recip_max = float((targets.J_ij * (~recip)[..., None, None].float()).abs().max().item())
            self.assertEqual(non_recip_max, 0.0)

    def test_zero_loss_identity_and_bernoulli_kl_grad_equivalence(self) -> None:
        """INV-VEP-DISTILL-IDENTITY-1: Identical student & teacher yield < 1e-6 on all 4 distill losses; grads match BCE."""
        from vep_train.distill import (
            VepDistillLossWeights,
            compute_distill_losses,
            compute_teacher_ensemble_targets,
            load_frozen_teacher_ensemble,
        )
        from vep_train.model import VepModelConfig, VepPottsGnn

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, batch = self._build_corpus_and_batch(root, [0, 0, 1], k_neighbors=16)

            ckpt = root / "teacher.pt"
            self._save_teacher_checkpoint(ckpt, seed=77, hidden_dim=32, num_layers=1, k_neighbors=16)
            cfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16, dropout=0.0)

            teachers, _ = load_frozen_teacher_ensemble([ckpt], cfg, device=torch.device("cpu"))
            targets = compute_teacher_ensemble_targets(teachers, batch, device=torch.device("cpu"))

            # Clone exact frozen teacher weights into student
            student = VepPottsGnn(cfg)
            student.load_state_dict(teachers[0].state_dict(), strict=True)
            student.eval()

            dw = VepDistillLossWeights(
                w_distill_h=1.0,
                w_distill_j=10.0,
                w_distill_kl=1.0,
                distill_temp=1.5,
                homolog_kl_scale=0.5,
                w_distill_indel=0.5,
                w_anchor=0.0,
            )
            stu_out = student(batch, return_aux=False)
            bd_id = compute_distill_losses(stu_out, targets, batch, dw, active_homolog_slots=(0,))
            self.assertLess(float(bd_id.distill_h_mse.item()), 1.0e-6)
            self.assertLess(float(bd_id.distill_j_mse.item()), 1.0e-6)
            self.assertLess(float(bd_id.distill_cond_kl.item()), 1.0e-6)
            self.assertLess(float(bd_id.distill_indel_kl.item()), 1.0e-6)
            self.assertLess(float(bd_id.distill_only.item()), 1.0e-6)
            self.assertLess(float(bd_id.total.item()), 1.0e-6)

            # Perturb student weights -> strictly positive finite losses & valid backward grads
            with torch.no_grad():
                for p in student.parameters():
                    p.add_(0.05)
            stu_out2 = student(batch, return_aux=True)
            dw_anc = replace(dw, w_anchor=0.15)
            bd_diff = compute_distill_losses(stu_out2, targets, batch, dw_anc, active_homolog_slots=(0,))
            self.assertGreater(float(bd_diff.distill_h_mse.item()), 0.0)
            self.assertGreater(float(bd_diff.distill_j_mse.item()), 0.0)
            self.assertGreater(float(bd_diff.distill_cond_kl.item()), 0.0)
            self.assertGreater(float(bd_diff.distill_indel_kl.item()), 0.0)
            self.assertGreater(float(bd_diff.anchor_total.item()), 0.0)
            bd_diff.total.backward()
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters()))
            for tp in teachers[0].parameters():
                self.assertIsNone(tp.grad)

            # Verify Bernoulli KL gradient wrt stu_indel matches BCE(stu_indel, sigmoid(tch_indel)) identically
            stu_ind_a = stu_out2.indel_logits.detach().clone().requires_grad_(True)
            stu_ind_b = stu_out2.indel_logits.detach().clone().requires_grad_(True)
            out_a = replace(stu_out2, indel_logits=stu_ind_a)
            dw_ind_only = VepDistillLossWeights(
                w_distill_h=0.0, w_distill_j=0.0, w_distill_kl=0.0, w_distill_indel=1.0, w_anchor=0.0
            )
            bd_kl = compute_distill_losses(out_a, targets, batch, dw_ind_only)
            bd_kl.distill_indel_kl.backward()

            from vep_train.constants import AuxPresenceFlags, ResidueAuxBits

            indel_valid = (
                batch["res_mask"].bool()
                & ((batch["aux_flags"].long() & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
                & ((batch["aux_site_flags"].long() & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
            )
            iv_f = indel_valid.unsqueeze(-1).float()
            bce_ref = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    stu_ind_b, torch.sigmoid(targets.indel_logits), reduction="none"
                )
                * iv_f
            ).sum() / (iv_f.sum() * 2.0).clamp_min(1.0)
            bce_ref.backward()
            assert stu_ind_a.grad is not None and stu_ind_b.grad is not None
            self.assertLess(float((stu_ind_a.grad - stu_ind_b.grad).abs().max().item()), 1.0e-6)

            # Edge cases: empty active homolog slots + zero MSA flags + zero reciprocal edges -> finite 0.0
            empty_batch = dict(batch)
            empty_batch["aux_flags"] = torch.zeros_like(batch["aux_flags"])
            empty_batch["rev_edge_slot"] = torch.full_like(batch["rev_edge_slot"], -1)
            bd_empty = compute_distill_losses(stu_out, targets, empty_batch, dw, active_homolog_slots=())
            self.assertEqual(float(bd_empty.distill_j_mse.item()), 0.0)
            self.assertEqual(float(bd_empty.distill_indel_kl.item()), 0.0)
            self.assertTrue(math.isfinite(float(bd_empty.total.item())))

    def test_fail_closed_teacher_validation_and_zero_step_guard(self) -> None:
        """Fail-closed teacher cardinality/graph/NaN validation + DISTILL_LOSS ep_steps==0 guard."""
        from vep_train.distill import (
            DistillSelectMetric,
            compute_distill_selection_metric,
            load_frozen_teacher_ensemble_cpu,
        )
        from vep_train.model import VepModelConfig

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_ckpt = root / "good_k16.pt"
            nan_ckpt = root / "nan_k16.pt"
            self._save_teacher_checkpoint(good_ckpt, seed=1, hidden_dim=32, num_layers=1, k_neighbors=16)
            self._save_teacher_checkpoint(nan_ckpt, seed=2, hidden_dim=32, num_layers=1, k_neighbors=16, corrupt_nan=True)

            stu_k16 = VepModelConfig.for_hidden_dim(48, num_layers=1, k_neighbors=16)
            stu_k32 = VepModelConfig.for_hidden_dim(48, num_layers=1, k_neighbors=32)

            with self.assertRaises(ValueError):
                load_frozen_teacher_ensemble_cpu([], stu_k16)
            with self.assertRaises(ValueError):
                load_frozen_teacher_ensemble_cpu([good_ckpt] * (PVVEP_MAX_MEMBERS + 1), stu_k16)
            with self.assertRaises(ValueError):
                load_frozen_teacher_ensemble_cpu([good_ckpt], stu_k32)
            with self.assertRaises(ValueError):
                load_frozen_teacher_ensemble_cpu([nan_ckpt], stu_k16)
            with self.assertRaises(FileNotFoundError):
                load_frozen_teacher_ensemble_cpu([root / "missing.pt"], stu_k16)

            # Zero-step guard for DISTILL_LOSS
            self.assertTrue(
                math.isinf(
                    compute_distill_selection_metric(
                        effective_metric=DistillSelectMetric.DISTILL_LOSS,
                        eval_report=None,
                        ep_steps=0,
                        mean_distill_only=0.0,
                    )
                )
            )
            self.assertTrue(
                math.isinf(
                    compute_distill_selection_metric(
                        effective_metric=DistillSelectMetric.DISTILL_LOSS,
                        eval_report=None,
                        ep_steps=3,
                        mean_distill_only=float("nan"),
                    )
                )
            )
            self.assertAlmostEqual(
                compute_distill_selection_metric(
                    effective_metric=DistillSelectMetric.DISTILL_LOSS,
                    eval_report=None,
                    ep_steps=3,
                    mean_distill_only=0.42,
                ),
                0.42,
                places=6,
            )

    def test_e2e_distill_resume_all_folds_and_pvvep_export_parity(self) -> None:
        """2-epoch CPU distill (2x d=32 -> 1x d=48), crash-atomic resume, --train-all-folds, and < 1e-4 PVVEP01 export."""
        from vep_train.distill import (
            CorpusMode,
            DistillSelectMetric,
            VepDistillConfig,
            distill_vep_model,
        )
        from vep_train.evaluate import load_model_from_checkpoint
        from vep_train.model import VepModelConfig
        from vep_train.train import load_validated_metrics_jsonl

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir, _ = self._build_corpus_and_batch(root, [0, 0, 1, 1, 2, 3, 4], k_neighbors=16)

            t1 = root / "teacher_fold0.pt"
            t2 = root / "teacher_fold2.pt"
            t_alt = root / "teacher_alt.pt"
            self._save_teacher_checkpoint(t1, seed=11, hidden_dim=32, num_layers=1, k_neighbors=16, wrap_orig_mod=True)
            self._save_teacher_checkpoint(t2, seed=22, hidden_dim=32, num_layers=1, k_neighbors=16, wrap_orig_mod=False)
            self._save_teacher_checkpoint(t_alt, seed=33, hidden_dim=32, num_layers=1, k_neighbors=16)

            stu_cfg = VepModelConfig.for_hidden_dim(48, num_layers=1, k_neighbors=16)

            # 1. Held-out val-fold=1 2-epoch distillation
            out_held = root / "distill_heldout"
            dcfg_held = VepDistillConfig(
                corpus_mode=CorpusMode.HELD_OUT_VAL,
                val_fold=1,
                epochs=2,
                lr=1.0e-3,
                lr_min=1.0e-4,
                warmup_steps=2,
                ema_decay=0.9,
                amp="none",
                num_workers=0,
                seed=42,
                eval_every=2,
                select_metric=DistillSelectMetric.HOMOLOG_PLUS_KL,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
                dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.10, shallow_shell_drop_prob=0.0),
            )
            res1 = distill_vep_model(
                teacher_paths=[t1, t2],
                shards_dir=shard_dir,
                out_dir=out_held,
                model_cfg=stu_cfg,
                distill_cfg=dcfg_held,
                device=torch.device("cpu"),
            )
            self.assertEqual(res1["epochs_completed"], 2)
            self.assertEqual(res1["num_teachers"], 2)
            self.assertEqual(res1["corpus_mode"], CorpusMode.HELD_OUT_VAL.value)
            self.assertTrue((out_held / "best.pt").is_file())
            self.assertTrue((out_held / "last.pt").is_file())
            rows1 = load_validated_metrics_jsonl(out_held / "metrics.jsonl")
            self.assertEqual(len(rows1), 2)
            self.assertFalse(bool(rows1[0]["eval_is_in_sample"]))

            # Plug-and-play compatibility with evaluate.py's strict=True loader
            loaded_stu, ckpt_meta = load_model_from_checkpoint(out_held / "best.pt", device=torch.device("cpu"))
            self.assertEqual(loaded_stu.cfg.hidden_dim, 48)
            self.assertEqual(ckpt_meta["weights_source"], "ema")

            # 2. Fail-closed resume rejections (swapped teacher & mismatched corpus_mode)
            with self.assertRaises(ValueError):
                distill_vep_model(
                    teacher_paths=[t1, t_alt],
                    shards_dir=shard_dir,
                    out_dir=out_held,
                    model_cfg=stu_cfg,
                    distill_cfg=replace(dcfg_held, epochs=3),
                    device=torch.device("cpu"),
                    resume_path=out_held / "last.pt",
                )
            with self.assertRaises(ValueError):
                distill_vep_model(
                    teacher_paths=[t1, t2],
                    shards_dir=shard_dir,
                    out_dir=out_held,
                    model_cfg=stu_cfg,
                    distill_cfg=replace(dcfg_held, corpus_mode=CorpusMode.ALL_FOLDS, epochs=3),
                    device=torch.device("cpu"),
                    resume_path=out_held / "last.pt",
                )

            # 3. Clean crash-atomic resume to epoch 3
            res_resume = distill_vep_model(
                teacher_paths=[t1, t2],
                shards_dir=shard_dir,
                out_dir=out_held,
                model_cfg=stu_cfg,
                distill_cfg=replace(dcfg_held, epochs=3),
                device=torch.device("cpu"),
                resume_path=out_held / "last.pt",
            )
            self.assertEqual(res_resume["epochs_completed"], 3)
            self.assertGreater(res_resume["global_step"], res1["global_step"])
            rows_res = load_validated_metrics_jsonl(out_held / "metrics.jsonl")
            self.assertEqual([r["epoch"] for r in rows_res], [1, 2, 3])

            # 4. --train-all-folds mode (100% of all 5 folds + Fold-1 in-sample telemetry)
            out_all = root / "distill_all_folds"
            dcfg_all = replace(
                dcfg_held,
                corpus_mode=CorpusMode.ALL_FOLDS,
                epochs=2,
                select_metric=DistillSelectMetric.DISTILL_LOSS,
            )
            res_all = distill_vep_model(
                teacher_paths=[t1, t2],
                shards_dir=shard_dir,
                out_dir=out_all,
                model_cfg=stu_cfg,
                distill_cfg=dcfg_all,
                device=torch.device("cpu"),
            )
            self.assertEqual(res_all["corpus_mode"], CorpusMode.ALL_FOLDS.value)
            self.assertEqual(res_all["select_metric_name"], DistillSelectMetric.DISTILL_LOSS.value)
            self.assertTrue((out_all / "best.pt").is_file())
            rows_all = load_validated_metrics_jsonl(out_all / "metrics.jsonl")
            self.assertTrue(bool(rows_all[0]["eval_is_in_sample"]))
            # Training on all 5 folds sees strictly more tokens per epoch than holding out fold 1
            self.assertGreater(int(rows_all[0]["train_tokens"]), int(rows1[0]["train_tokens"]))

            # 5. --train-all-folds on fold-0-only slice (fallback to DISTILL_LOSS + resume metric preservation)
            shard_f0_dir, _ = self._build_corpus_and_batch(root / "f0_only", [0, 0, 0], k_neighbors=16)
            out_f0 = root / "distill_f0_fallback"
            dcfg_f0 = replace(
                dcfg_held,
                corpus_mode=CorpusMode.ALL_FOLDS,
                val_fold=1,
                epochs=1,
                select_metric=DistillSelectMetric.HOMOLOG_PLUS_KL,
            )
            res_f0_1 = distill_vep_model(
                teacher_paths=[t1],
                shards_dir=shard_f0_dir,
                out_dir=out_f0,
                model_cfg=stu_cfg,
                distill_cfg=dcfg_f0,
                device=torch.device("cpu"),
            )
            self.assertEqual(res_f0_1["select_metric_name"], DistillSelectMetric.DISTILL_LOSS.value)
            self.assertTrue(math.isfinite(res_f0_1["best_val_nll"]))
            self.assertTrue((out_f0 / "best.pt").is_file())
            res_f0_2 = distill_vep_model(
                teacher_paths=[t1],
                shards_dir=shard_f0_dir,
                out_dir=out_f0,
                model_cfg=stu_cfg,
                distill_cfg=replace(dcfg_f0, epochs=2),
                device=torch.device("cpu"),
                resume_path=out_f0 / "last.pt",
            )
            self.assertEqual(res_f0_2["select_metric_name"], DistillSelectMetric.DISTILL_LOSS.value)
            self.assertLessEqual(res_f0_2["best_val_nll"], res_f0_1["best_val_nll"])

            # 6. Export distilled d=48 student to PVVEP01 (K=1) and verify < 1e-4 PyTorch-vs-NumPy parity across 3 regimes
            gcfg = DualGraphConfig.for_k(k_neighbors=16)
            with PvvshdCorpus(shard_dir, folds={1}) as corpus:
                s0 = replace(corpus[0], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=99))
                verify_samples = [
                    build_compact_sample_numpy(s0, is_training=False, forced_regime=reg, graph_cfg=gcfg)
                    for reg in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY, ModalityRegime.MSA_ONLY)
                ]
                del s0

            out_pvvep = root / "student_d48_distilled.pvvep"
            meta = export_pvvep_binary(
                checkpoints=[out_all / "best.pt"],
                out_path=out_pvvep,
                verify_samples=verify_samples,
                parity_tol=1.0e-4,
            )
            self.assertEqual(meta["num_members"], 1)
            self.assertEqual(meta["hidden_dim"], 48)
            self.assertEqual(meta["aux_heads_exported"], 0)
            self.assertTrue(meta["parity"]["passed"])
            self.assertLess(meta["parity"]["overall_max_abs_diff"], 1.0e-4)


if __name__ == "__main__":
    unittest.main()
