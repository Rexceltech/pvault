# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pipeline & wire invariant regression tests (Arm-B GaussDCA, resume compat, progressive crop, dev_v5_oof, header validation)."""

from __future__ import annotations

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
from ..training.optim import seed_everything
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


if __name__ == "__main__":
    unittest.main()
