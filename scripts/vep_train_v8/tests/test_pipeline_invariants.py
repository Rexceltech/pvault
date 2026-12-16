# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pipeline & wire invariant regression tests (Arm-B GaussDCA, resume compat, progressive crop, dev_v5_oof, header validation)."""

from __future__ import annotations

import ast
import copy
import csv
import dataclasses
import json
import math
import pickle
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..constants import (
    AA_ALPHABET,
    EVO_V6_MODEL_ARCH,
    STRUCT3D_V4_MODEL_ARCH,
    AmpDtype,
    OptimizerKind,
    SelectMetric,
    TowerKind,
)
from ..data.batching import (
    EpochSampleIndex,
    TokenBudgetBatchSampler,
    TowerShardDataset,
    collate_evo_v6_packed,
    scan_corpus_metadata,
)
from ..data.shards import PvvshdCorpus
from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from ..training.dev_panel import _resolve_dev_pvvshd_dir, evaluate_dev_panel, preload_dev_panel
from ..training.eval_loop import validate_resume_compat
from ..training.loop import TokenBatchConfig, TrainConfig, _collate_fn, _estimate_total_steps, train_model
from ..training.losses import LossWeights, compute_evo_v6_losses
from ..training.optim import (
    ModelEma,
    MuonWithAdamW,
    partition_params_for_muon,
    seed_everything,
    zeropower_via_newtonschulz5_batched,
)
from ..wire.export import export_pvvep08_binary
from ..wire.format import MmapPvvep08Model, Pvvep08Header
from ._synth_shards import write_synthetic_pvvshd04_corpus


class TestPipelineInvariants(unittest.TestCase):
    def test_evo_v6_arm_b_gauss_dca_plumbing_and_nonzero_grad(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=6101)
            ecfg = EvoV6Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
            )
            sf, metas = scan_corpus_metadata(shd, tower_kind=TowerKind.EVO_V6, folds={0})
            ds = TowerShardDataset(
                shard_dir=shd, shard_files=sf, metas=metas,
                tower_kind=TowerKind.EVO_V6, k_neighbors=ecfg.k_neighbors,
                use_gauss_dca_skip=ecfg.use_gauss_dca_skip,
                use_blosum_pca4_edge=ecfg.use_blosum_pca4_edge,
                is_training=True, dropout_cfg=DEFAULT_MODALITY_DROPOUT,
            )
            try:
                items = [ds[EpochSampleIndex(i, 1)] for i in range(len(ds))]
            finally:
                ds.close()
            batch = collate_evo_v6_packed(items, pad_multiple=32)  # type: ignore[arg-type]
            self.assertGreater(int(batch["gdca_u"].numel()), 0, "TowerShardDataset must populate non-empty Arm-B gdca_u")

            seed_everything(61)
            model = EvoTowerV6(ecfg).train()
            out = model(batch)
            bd = compute_evo_v6_losses(out, batch, LossWeights.for_tower(TowerKind.EVO_V6), decoupled_masking=True)
            torch.autograd.backward(bd.total)
            assert model.gauss_dca_gate_fc1 is not None and model.gauss_dca_gate_fc2 is not None
            assert model.gauss_dca_gate_fc1.weight.grad is not None and model.gauss_dca_gate_fc2.weight.grad is not None
            self.assertGreater(float(model.gauss_dca_gate_fc1.weight.grad.abs().max().item()), 0.0)
            self.assertGreater(float(model.gauss_dca_gate_fc2.weight.grad.abs().max().item()), 0.0)

    def test_validate_resume_compat_fail_closed(self) -> None:
        ecfg = EvoV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
            use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
        )
        tcfg = TrainConfig(
            tower_kind=TowerKind.EVO_V6, val_fold=1, epochs=4,
            optimizer_kind=OptimizerKind.MUON, amp=AmpDtype.NONE,
        )
        sha_low = "a" * 64
        base_ckpt: dict[str, Any] = {
            "model_arch": EVO_V6_MODEL_ARCH,
            "tower_kind": TowerKind.EVO_V6.value,
            "select_metric_name": SelectMetric.EVO_MASKED_COMPOSITE.value,
            "model_config": ecfg.to_dict(),
            "train_config": {"val_fold": 1, "optimizer_kind": OptimizerKind.MUON.value},
            "fold_override_sha256": sha_low.upper(),
        }
        # Exact + case-normalized SHA-256 passes
        validate_resume_compat(base_ckpt, ecfg, tcfg, current_fold_override_sha256=sha_low)

        bad_cases: list[tuple[dict[str, Any], EvoV6Config, TrainConfig, str | None]] = [
            ({**base_ckpt, "model_arch": STRUCT3D_V4_MODEL_ARCH}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "tower_kind": TowerKind.STRUCT3D_V4.value}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "select_metric_name": SelectMetric.EVO_POTTS_NLL.value}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "select_metric_name": None}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "train_config": {"val_fold": 2, "optimizer_kind": "muon"}}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "train_config": {"val_fold": 1, "optimizer_kind": "adamw"}}, ecfg, tcfg, sha_low),
            (base_ckpt, ecfg, tcfg, "b" * 64),
            ({**base_ckpt, "model_config": {**ecfg.to_dict(), "hidden_dim": 64}}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "model_config": {**ecfg.to_dict(), "use_blosum_pca4_edge": False}}, ecfg, tcfg, sha_low),
            ({**base_ckpt, "model_config": {**ecfg.to_dict(), "use_gauss_dca_skip": False}}, ecfg, tcfg, sha_low),
        ]
        for bad_ckpt, m_cfg, tr_cfg, cur_sha in bad_cases:
            with self.assertRaises(ValueError):
                validate_resume_compat(bad_ckpt, m_cfg, tr_cfg, current_fold_override_sha256=cur_sha)

        scfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8)
        stcfg = TrainConfig(tower_kind=TowerKind.STRUCT3D_V4, val_fold=1, epochs=4, amp=AmpDtype.NONE)
        s_ckpt: dict[str, Any] = {
            "model_arch": STRUCT3D_V4_MODEL_ARCH,
            "tower_kind": TowerKind.STRUCT3D_V4.value,
            "select_metric_name": SelectMetric.STRUCT3D_WT_NLL.value,
            "model_config": {**scfg.to_dict(), "partner_k_neighbors": 8},
            "train_config": {"val_fold": 1, "optimizer_kind": OptimizerKind.MUON.value},
            "fold_override_sha256": None,
        }
        with self.assertRaises(ValueError):
            validate_resume_compat(s_ckpt, scfg, stcfg, current_fold_override_sha256=None)

    def test_two_phase_progressive_crop_total_steps_and_phase2_len(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            specs = [(f"P{i:05d}", 600, 0, 128.0) for i in range(6)]
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", specs=specs, seed=6202)
            _, metas = scan_corpus_metadata(shd, tower_kind=TowerKind.EVO_V6, folds={0})
            tcfg = TrainConfig(
                tower_kind=TowerKind.EVO_V6, epochs=10,
                batch=TokenBatchConfig(max_tokens=1024, max_batch_size=16),
                progressive_crop_len=256, progressive_crop_until_epoch=4,
            )
            self.assertEqual(tcfg.effective_crop_len_for_epoch(1), 256)
            self.assertEqual(tcfg.effective_crop_len_for_epoch(4), 256)
            self.assertEqual(tcfg.effective_crop_len_for_epoch(5), DEFAULT_MODALITY_DROPOUT.max_train_crop_len)

            sampler = TokenBudgetBatchSampler(
                metas=metas, tower_kind=TowerKind.EVO_V6,
                max_tokens=1024, max_batch_size=16, max_effective_len=256,
                shuffle=False, bucket_jitter=0.0, include_epoch=True, pack_mode=True,
            )
            total = _estimate_total_steps(sampler, tcfg)
            self.assertEqual(sampler.max_effective_len, 256)
            # Phase 1: 6 * 256 = 1536 tokens -> 2 batches/ep * 4 ep = 8 steps
            # Phase 2: 6 * 512 = 3072 tokens -> 3 batches/ep * 6 ep = 18 steps => total 26 != 20
            self.assertEqual(total, 4 * 2 + 6 * 3)

    def test_dev_panel_real_v5_oof_csv_schema_and_sibling_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev_dir = root / "vep_disjoint_dev_v5_oof"
            shd_dir = dev_dir / "pvvshd04"
            write_synthetic_pvvshd04_corpus(shd_dir, seed=6303)
            with PvvshdCorpus(shd_dir) as corp:
                accs = [corp[i].accession for i in range(4)]
                seqs = ["".join(AA_ALPHABET[int(a)] for a in corp[i].aa_u8) for i in range(4)]

            def _alt(ch: str) -> str:
                return "V" if ch != "V" else "A"

            with (dev_dir / "s669_disjoint.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
                for pos1 in (2, 3, 4, 5):
                    w.writerow([accs[0], seqs[0][pos1 - 1], pos1, _alt(seqs[0][pos1 - 1]), -0.4 * pos1])

            with (dev_dir / "clinvar_v4_oof_stratified.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "label", "is_giant"])
                w.writerow([accs[0], seqs[0][1], 2, _alt(seqs[0][1]), 1, 0])
                w.writerow([accs[0], seqs[0][2], 3, _alt(seqs[0][2]), 0, 0])
                w.writerow([accs[1], seqs[1][1], 2, _alt(seqs[1][1]), 1, 1])  # giant must be excluded

            with (dev_dir / "megascale_disjoint_subs.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "domain_origin", "n_muts", "mutant", "ddg_ml"])
                for origin, acc, seq in (("de_novo", accs[2], seqs[2]), ("natural", accs[3], seqs[3])):
                    w.writerow([acc, origin, 1, f"{seq[1]}2{_alt(seq[1])}", -1.1])
                    w.writerow([acc, origin, 1, f"{seq[2]}3{_alt(seq[2])}", 0.3])
                    w.writerow([acc, origin, 2, f"{seq[1]}2{_alt(seq[1])}:{seq[2]}3{_alt(seq[2])}", -1.7])
                    w.writerow([acc, origin, 2, f"{seq[1]}2{_alt(seq[1])}:{seq[3]}4{_alt(seq[3])}", -0.2])

            alt_dev = root / "other_dev"
            alt_dev.mkdir()
            self.assertEqual(_resolve_dev_pvvshd_dir(alt_dev, None), shd_dir)

            scfg = Struct3dV4Config.for_hidden_dim(hidden_dim=24, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8)
            panel_s = preload_dev_panel(dev_dir, tower_kind=TowerKind.STRUCT3D_V4, model_cfg=scfg)
            self.assertIn(accs[0], panel_s.s669_rows)
            self.assertEqual(panel_s.s669_rows[accs[0]][0][0], 1)  # pos_1based=2 -> pos0=1
            self.assertNotIn(accs[1], panel_s.clinvar_rows)  # is_giant==1 skipped
            res_s = evaluate_dev_panel(Struct3dTowerV4(scfg).eval(), panel_s, device=torch.device("cpu"))
            self.assertTrue(math.isfinite(float(res_s["s669_mean_rho"])))
            self.assertTrue(math.isfinite(float(res_s["clinvar_pooled_auroc"])))
            self.assertTrue(math.isfinite(float(res_s["megascale_denovo_rho"])))
            self.assertTrue(math.isfinite(float(res_s["megascale_natural_rho"])))

            ecfg = EvoV6Config.for_hidden_dim(hidden_dim=24, num_layers=2, k_neighbors=10, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)
            panel_e = preload_dev_panel(dev_dir, tower_kind=TowerKind.EVO_V6, model_cfg=ecfg)
            self.assertGreater(len(panel_e.samples), 0)
            self.assertGreater(int(panel_e.samples[0].gdca_u.size), 0)  # type: ignore[union-attr]
            res_e = evaluate_dev_panel(EvoTowerV6(ecfg).eval(), panel_e, device=torch.device("cpu"))
            self.assertTrue(math.isfinite(float(res_e["s669_mean_rho"])))

    def test_wire_header_strict_validation_and_atomic_meta_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scfg = Struct3dV4Config.for_hidden_dim(hidden_dim=24, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8)
            sm = Struct3dTowerV4(scfg).eval()
            s_ckpt = root / "s3d.pt"
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": scfg.to_dict(), "model_state_dict": sm.state_dict()}, s_ckpt)
            out_bin = root / "m.pvvep"
            out_meta = root / "m.meta.json"
            export_pvvep08_binary(
                struct3d_checkpoints=[s_ckpt], out_path=out_bin,
                out_meta_json=out_meta, auto_synthetic_verify=False,
            )
            self.assertTrue(out_meta.is_file())
            self.assertEqual(json.loads(out_meta.read_text(encoding="utf-8"))["format"], "PVVEP08")

            with MmapPvvep08Model(out_bin) as mm:
                hdr = mm.header

            bad_headers: list[Pvvep08Header] = [
                dataclasses.replace(hdr, ensemble_combine_mode=1),
                dataclasses.replace(hdr, weight_dtype=1),
                dataclasses.replace(hdr, s3d_payload_offset=0),
                dataclasses.replace(hdr, evo_payload_offset=hdr.s3d_payload_offset),
                dataclasses.replace(hdr, evo_member_stride_bytes=64),
                dataclasses.replace(hdr, payload_bytes=hdr.payload_bytes + 64),
            ]
            for bh in bad_headers:
                with self.assertRaises(ValueError):
                    bh.validate()

    def test_evo_v6_packed_forkserver_dataloader_picklable_and_runs(self) -> None:
        fn = _collate_fn(TowerKind.EVO_V6, pack_tokens=True, pad_multiple=256)
        rt = pickle.loads(pickle.dumps(fn))
        self.assertTrue(callable(rt))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd = write_synthetic_pvvshd04_corpus(root / "shards", seed=6404)
            ecfg = EvoV6Config.for_hidden_dim(
                hidden_dim=24, num_layers=2, k_neighbors=10, dropout=0.0,
                use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
            )
            tcfg = TrainConfig(
                tower_kind=TowerKind.EVO_V6, val_fold=1, epochs=1, eval_every=1,
                amp=AmpDtype.NONE, compile_model=False, pack_tokens=True,
                pack_pad_multiple=32, num_workers=1,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=2, eval_max_tokens=256),
            )
            summary = train_model(
                shards_dir=shd, out_dir=root / "run_fs", model_cfg=ecfg, train_cfg=tcfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(summary["epochs_completed"], 1)
            self.assertGreater(summary["global_step"], 0)
            self.assertTrue((root / "run_fs" / "last.pt").is_file())

    def test_cli_and_loss_defaults_match_a100_contract(self) -> None:
        from ..calibration.__main__ import build_arg_parser as build_calib_parser
        from ..constants import MAX_PARTNER_RESIDUES
        from ..training.__main__ import build_arg_parser as build_train_parser
        from ..training.losses import LossWeights

        tr_args = build_train_parser().parse_args(
            ["--train-tower", "struct3d_v4", "--shards-dir", "/tmp/s", "--out-dir", "/tmp/o"]
        )
        self.assertEqual(int(tr_args.max_batch_size), 32)
        self.assertEqual(int(tr_args.max_partner_nodes), int(MAX_PARTNER_RESIDUES))
        self.assertEqual(int(TokenBatchConfig().max_batch_size), 32)

        cal_args = build_calib_parser().parse_args(
            ["--checkpoint", "c.pt", "--shards-dir", "s", "--fold-override", "f.json", "--out-json", "o.json"]
        )
        self.assertEqual(int(cal_args.max_batch_size), 32)

        lw_s3d = LossWeights.for_tower(TowerKind.STRUCT3D_V4)
        self.assertAlmostEqual(lw_s3d.w_indel_hmm, 0.25)
        self.assertAlmostEqual(lw_s3d.w_ins_aa, 0.15)
        lw_evo = LossWeights.for_tower(TowerKind.EVO_V6)
        self.assertAlmostEqual(lw_evo.w_indel_hmm, 0.50)
        self.assertAlmostEqual(lw_evo.w_ins_aa, 0.25)

    @staticmethod
    def _ref_newtonschulz5_single(g: Tensor, *, steps: int = 5, eps: float = 1.0e-7) -> Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
        x = g.to(dtype=work_dtype)
        transposed = int(x.shape[0]) > int(x.shape[1])
        if transposed:
            x = x.transpose(0, 1)
        norms = x.to(torch.float32).norm(dim=(-2, -1), keepdim=True).to(dtype=work_dtype)
        x = x / (norms + eps)
        for _ in range(int(steps)):
            a_mat = torch.matmul(x, x.transpose(0, 1))
            b_mat = b * a_mat + c * torch.matmul(a_mat, a_mat)
            x = a * x + torch.matmul(b_mat, x)
        if transposed:
            x = x.transpose(0, 1)
        out: Tensor = x.to(dtype=g.dtype)
        return out

    @classmethod
    def _ref_unbatched_step(cls, opt: MuonWithAdamW) -> None:
        """Exact legacy per-parameter unbatched Muon + AdamW reference loop."""
        with torch.no_grad():
            for group in opt.param_groups:
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                if group["use_muon"]:
                    beta = float(group["momentum"])
                    ns_steps = int(group["ns_steps"])
                    for p in group["params"]:
                        grad = p.grad
                        if grad is None:
                            continue
                        st = opt.state[p]
                        if "momentum_buffer" not in st:
                            st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                        buf: Tensor = st["momentum_buffer"]
                        g_f = grad.to(torch.float32)
                        buf.mul_(beta).add_(g_f)
                        nesterov = g_f.add(buf, alpha=beta)
                        orth = cls._ref_newtonschulz5_single(nesterov, steps=ns_steps)
                        rms_scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth.to(dtype=p.dtype), alpha=-lr * rms_scale)
                else:
                    beta1, beta2 = group["betas"]
                    eps = float(group["eps"])
                    for p in group["params"]:
                        grad = p.grad
                        if grad is None:
                            continue
                        st = opt.state[p]
                        if "step" not in st:
                            st["step"] = 0
                            st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                            st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                        st["step"] = int(st["step"]) + 1
                        step_i = int(st["step"])
                        exp_avg: Tensor = st["exp_avg"]
                        exp_avg_sq: Tensor = st["exp_avg_sq"]
                        g_f = grad.to(torch.float32)
                        exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                        exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                        bc1 = 1.0 - (float(beta1) ** step_i)
                        bc2 = 1.0 - (float(beta2) ** step_i)
                        denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_((exp_avg / bc1 / denom).to(dtype=p.dtype), alpha=-lr)

    def test_batched_muon_with_adamw_3step_parity_and_sparse_grads(self) -> None:
        s3d_cfg = Struct3dV4Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0,
        )
        evo_cfg = EvoV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, dropout=0.0,
            use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
        )
        for seed, model_ctor in ((701, lambda: Struct3dTowerV4(s3d_cfg)), (702, lambda: EvoTowerV6(evo_cfg))):
            seed_everything(seed)
            m_ref = model_ctor().train()
            m_bat = copy.deepcopy(m_ref).train()

            # Confirm all 3 Muon aspect ratios (m > n, m == n, m < n) are exercised.
            part = partition_params_for_muon(m_bat)
            self.assertTrue(any(p.shape[0] > p.shape[1] for p in part.muon_params))
            self.assertTrue(any(p.shape[0] == p.shape[1] for p in part.muon_params))
            self.assertTrue(any(p.shape[0] < p.shape[1] for p in part.muon_params))

            opt_ref = MuonWithAdamW(m_ref, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
            opt_bat = MuonWithAdamW(m_bat, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
            ema_bat = ModelEma(m_bat, decay=0.99)
            ema_ref_shadow = {
                n: p.detach().to(dtype=torch.float32).clone()
                for n, p in m_ref.named_parameters()
                if p.requires_grad
            }

            gen = torch.Generator().manual_seed(seed + 100)
            ref_named = list(m_ref.named_parameters())
            bat_named = list(m_bat.named_parameters())

            # Step 0: all-None grads must be a clean no-op with zero state mutation.
            opt_bat.zero_grad(set_to_none=True)
            opt_bat.step()
            self.assertEqual(len(opt_bat.state), 0)

            for step_idx in range(3):
                for idx, ((_, pr), (_, pb)) in enumerate(zip(ref_named, bat_named, strict=True)):
                    # On step 1 (middle step), drop grads on every 5th param to test sparse grads & divergent AdamW step counts.
                    if step_idx == 1 and (idx % 5 == 0):
                        pr.grad = None
                        pb.grad = None
                    else:
                        g = torch.randn(pr.shape, dtype=pr.dtype, generator=gen) * 0.05
                        pr.grad = g.clone()
                        pb.grad = g.clone()
                self._ref_unbatched_step(opt_ref)
                opt_bat.step()

                # Reference unbatched EMA vs vectorized ModelEma.update
                ema_bat.update(m_bat)
                d_eff = min(0.99, float(1 + (step_idx + 1)) / float(10 + (step_idx + 1)))
                with torch.no_grad():
                    for name, pr in ref_named:
                        if name in ema_ref_shadow:
                            ema_ref_shadow[name].lerp_(pr.detach().to(dtype=torch.float32), 1.0 - d_eff)

            for (name, pr), (_, pb) in zip(ref_named, bat_named, strict=True):
                self.assertLessEqual(float((pr - pb).abs().max().item()), 1.0e-6, f"param mismatch {name}")
                self.assertLessEqual(
                    float((ema_ref_shadow[name] - ema_bat.shadow[name]).abs().max().item()),
                    1.0e-6,
                    f"ema mismatch {name}",
                )
                sr, sb = opt_ref.state[pr], opt_bat.state[pb]
                self.assertEqual(set(sr.keys()), set(sb.keys()), f"state keys mismatch {name}")
                if "momentum_buffer" in sr:
                    self.assertLessEqual(
                        float((sr["momentum_buffer"] - sb["momentum_buffer"]).abs().max().item()),
                        1.0e-6,
                        f"momentum_buffer mismatch {name}",
                    )
                else:
                    self.assertEqual(int(sr["step"]), int(sb["step"]), f"adamw step mismatch {name}")
                    self.assertLessEqual(
                        float((sr["exp_avg"] - sb["exp_avg"]).abs().max().item()),
                        1.0e-6,
                        f"exp_avg mismatch {name}",
                    )
                    self.assertLessEqual(
                        float((sr["exp_avg_sq"] - sb["exp_avg_sq"]).abs().max().item()),
                        1.0e-6,
                        f"exp_avg_sq mismatch {name}",
                    )

        # Mixed-precision bfloat16 parameter parity (zero NaN, fp32 optimizer states preserved)
        seed_everything(703)
        m_bf_ref = EvoTowerV6(evo_cfg).to(dtype=torch.bfloat16).train()
        m_bf_bat = copy.deepcopy(m_bf_ref).train()
        opt_bf_ref = MuonWithAdamW(m_bf_ref, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
        opt_bf_bat = MuonWithAdamW(m_bf_bat, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
        gen_bf = torch.Generator().manual_seed(704)
        for pr, pb in zip(m_bf_ref.parameters(), m_bf_bat.parameters(), strict=True):
            g = torch.randn(pr.shape, dtype=torch.bfloat16, generator=gen_bf) * 0.05
            pr.grad = g.clone()
            pb.grad = g.clone()
        self._ref_unbatched_step(opt_bf_ref)
        opt_bf_bat.step()
        for (name, pr), (_, pb) in zip(m_bf_ref.named_parameters(), m_bf_bat.named_parameters(), strict=True):
            self.assertTrue(bool(torch.isfinite(pb).all().item()), f"non-finite bf16 param {name}")
            self.assertLessEqual(float((pr.float() - pb.float()).abs().max().item()), 1.0e-3, f"bf16 mismatch {name}")
            st = opt_bf_bat.state[pb]
            for buf_key in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                if buf_key in st:
                    self.assertEqual(st[buf_key].dtype, torch.float32)

        # Edge cases on zeropower_via_newtonschulz5_batched & invalid Muon param ndim
        g2 = torch.randn(24, 16)
        self.assertLessEqual(
            float((zeropower_via_newtonschulz5_batched(g2) - self._ref_newtonschulz5_single(g2)).abs().max().item()),
            1.0e-6,
        )
        g4 = torch.randn(2, 3, 16, 20)
        out4 = zeropower_via_newtonschulz5_batched(g4)
        self.assertEqual(tuple(out4.shape), (2, 3, 16, 20))
        self.assertEqual(tuple(zeropower_via_newtonschulz5_batched(torch.empty(0, 16, 16)).shape), (0, 16, 16))
        with self.assertRaises(ValueError):
            zeropower_via_newtonschulz5_batched(torch.randn(16))
        with self.assertRaises(ValueError):
            zeropower_via_newtonschulz5_batched(g2, steps=-1)
        # Non-2D parameter injected into a Muon group fails closed; closure runs with grad enabled.
        p1d = torch.nn.Parameter(torch.randn(16))
        p1d.grad = torch.randn(16)
        opt_bad = MuonWithAdamW(EvoTowerV6(evo_cfg))
        opt_bad.param_groups[0]["params"] = [p1d]
        with self.assertRaises(ValueError):
            opt_bad.step()
        grad_enabled_in_closure: list[bool] = []
        opt_cl = MuonWithAdamW(EvoTowerV6(evo_cfg))

        def _closure() -> float:
            grad_enabled_in_closure.append(torch.is_grad_enabled())
            return 1.25

        cl_ret = opt_cl.step(_closure)
        self.assertEqual(cl_ret, 1.25)
        self.assertEqual(grad_enabled_in_closure, [True])

    def test_batched_muon_hotswap_resume_from_legacy_state_dict(self) -> None:
        s3d_cfg = Struct3dV4Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0,
        )
        evo_cfg = EvoV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, dropout=0.0,
            use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
        )
        with tempfile.TemporaryDirectory() as td:
            for tag, seed, model_ctor in (
                ("s3d", 801, lambda: Struct3dTowerV4(s3d_cfg)),
                ("evo", 802, lambda: EvoTowerV6(evo_cfg)),
            ):
                seed_everything(seed)
                m_legacy = model_ctor().train()
                opt_legacy = MuonWithAdamW(m_legacy, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
                gen = torch.Generator().manual_seed(seed + 50)
                # Run 2 steps with legacy unbatched reference loop
                for _ in range(2):
                    for p in m_legacy.parameters():
                        p.grad = torch.randn(p.shape, dtype=p.dtype, generator=gen) * 0.05
                    self._ref_unbatched_step(opt_legacy)

                # Save legacy checkpoint to disk
                ckpt_path = Path(td) / f"legacy_{tag}_last.pt"
                torch.save(
                    {
                        "model_state_dict": {k: v.detach().cpu().clone() for k, v in m_legacy.state_dict().items()},
                        "optimizer_state_dict": opt_legacy.state_dict(),
                    },
                    ckpt_path,
                )

                # Hot-swap load into fresh model + batched MuonWithAdamW
                ckpt: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                m_resumed = model_ctor().train()
                m_resumed.load_state_dict(ckpt["model_state_dict"], strict=True)
                opt_resumed = MuonWithAdamW(m_resumed, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
                opt_resumed.load_state_dict(ckpt["optimizer_state_dict"])

                # Run step 3 on both legacy reference and hot-swapped batched optimizer
                for pl, pr in zip(m_legacy.parameters(), m_resumed.parameters(), strict=True):
                    g = torch.randn(pl.shape, dtype=pl.dtype, generator=gen) * 0.05
                    pl.grad = g.clone()
                    pr.grad = g.clone()
                self._ref_unbatched_step(opt_legacy)
                opt_resumed.step()

                for (name, pl), (_, pr) in zip(m_legacy.named_parameters(), m_resumed.named_parameters(), strict=True):
                    self.assertLessEqual(float((pl - pr).abs().max().item()), 1.0e-6, f"resume param {tag} {name}")
                    sl, sr = opt_legacy.state[pl], opt_resumed.state[pr]
                    if "momentum_buffer" in sl:
                        self.assertLessEqual(
                            float((sl["momentum_buffer"] - sr["momentum_buffer"]).abs().max().item()),
                            1.0e-6,
                            f"resume momentum_buffer {tag} {name}",
                        )
                    else:
                        self.assertEqual(int(sl["step"]), int(sr["step"]))
                        self.assertLessEqual(
                            float((sl["exp_avg"] - sr["exp_avg"]).abs().max().item()),
                            1.0e-6,
                            f"resume exp_avg {tag} {name}",
                        )

            # Verify post-load_state_dict coercion when step is a 0-d Tensor or state buffers were cast to bfloat16
            seed_everything(803)
            m_bf = EvoTowerV6(evo_cfg).to(dtype=torch.bfloat16).train()
            opt_bf = MuonWithAdamW(m_bf, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
            saved_sd = copy.deepcopy(opt_legacy.state_dict())
            for st_val in saved_sd["state"].values():
                if "step" in st_val:
                    st_val["step"] = torch.tensor(int(st_val["step"]))
            opt_bf.load_state_dict(saved_sd)
            for p in m_bf.parameters():
                p.grad = torch.ones_like(p) * 0.01
            opt_bf.step()
            for p in m_bf.parameters():
                self.assertTrue(bool(torch.isfinite(p).all().item()))
                st = opt_bf.state[p]
                if "momentum_buffer" in st:
                    self.assertEqual(st["momentum_buffer"].dtype, torch.float32)
                else:
                    self.assertIsInstance(st["step"], int)
                    self.assertEqual(st["exp_avg"].dtype, torch.float32)
                    self.assertEqual(st["exp_avg_sq"].dtype, torch.float32)

    def test_optim_python310_ast_compat(self) -> None:
        optim_path = Path(__file__).resolve().parent.parent / "training" / "optim.py"
        src = optim_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(optim_path), feature_version=(3, 10))
        self.assertIsInstance(tree, ast.Module)


if __name__ == "__main__":
    unittest.main()
