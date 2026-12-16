# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for RM-191 Phase 2B `train_v2.py` pre-GPU polish:
- `--profile` / `--profile-steps` atomic trace, summary & flame-graph `.stacks` export
- `Struct3dTowerV4` live `phys_skip_weights` + `phys_skip_anchor_loss` logging in `metrics.jsonl`
- `validate_v2_resume_compat` fail-closed `use_blosum_pca4_edge` check (`P2-1`)
- `preload_v2_dev_panel` / `evaluate_preloaded_v2_dev_panel` MegaScale 2-body `J_ij` epistasis,
  3D-only DeNovo admission, and `--dev-pvvshd-dir` / sibling fallback (`P0-1`)
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from vep_train.constants import AuxPresenceFlags, MsaDepthTier
from vep_train.features import ModalityDropoutConfig, TokenBatchConfig
from vep_train.model_v2 import EVO_V6_MODEL_ARCH, IndependentTowerKind
from vep_train.pvvep08 import (
    EvoTowerV6,
    EvoTowerV6Config,
    Struct3dTowerV4,
    Struct3dTowerV4Config,
    build_synthetic_evo_v6_sample,
    collate_evo_v6_packed,
)
from vep_train.tests.test_v40_evotower import _write_synthetic_pvvshd04_corpus
from vep_train.train_v2 import (
    V2TrainConfig,
    evaluate_preloaded_v2_dev_panel,
    preload_v2_dev_panel,
    train_v2_model,
    validate_v2_resume_compat,
)


class TestTrainV2PreGpuPolish(unittest.TestCase):
    def test_profile_and_s3d_v4_phys_skip_logging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shd_dir = Path(td) / "shards"
            out_dir = Path(td) / "run_s3d"
            _write_synthetic_pvvshd04_corpus(shd_dir)

            s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(
                hidden_dim=32,
                num_layers=2,
                k_neighbors=8,
                partner_k_neighbors=4,
            )
            train_cfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=1,
                lr=1e-3,
                lr_min=1e-4,
                amp="none",
                num_workers=0,
                eval_every=1,
                profile_steps=2,
                batch=TokenBatchConfig(max_tokens=128, max_batch_size=1, eval_max_tokens=128),
                dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.0, shallow_shell_drop_prob=0.0),
            )
            res = train_v2_model(
                shards_dir=shd_dir,
                out_dir=out_dir,
                model_cfg=s3d_cfg,
                train_cfg=train_cfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(res["epochs_completed"], 1)

            # Verify atomic profiler artifacts (Chrome trace, summary, CPU flame-graph stacks)
            trace_gz = out_dir / "profile_trace.json.gz"
            summary_txt = out_dir / "profile_summary.txt"
            flame_cpu = out_dir / "profile_flame_cpu.stacks"
            self.assertTrue(trace_gz.is_file(), "Missing profile_trace.json.gz")
            self.assertTrue(summary_txt.is_file(), "Missing profile_summary.txt")
            self.assertTrue(flame_cpu.is_file(), "Missing profile_flame_cpu.stacks")
            flame_lines = [ln for ln in flame_cpu.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreater(len(flame_lines), 0, "profile_flame_cpu.stacks must be non-empty")
            self.assertTrue(
                any(";" in ln and ln.rsplit(" ", 1)[-1].isdigit() for ln in flame_lines),
                f"Expected collapsed stack lines '<frames> <us>', got: {flame_lines[:3]}",
            )
            with gzip.open(trace_gz, "rt", encoding="utf-8") as fh:
                trace_obj = json.load(fh)
            self.assertIn("traceEvents", trace_obj)
            self.assertIn("self_cpu_time_total", summary_txt.read_text(encoding="utf-8"))

            # Verify P1-5 Struct3dTowerV4 skip scalars & anchor loss in metrics.jsonl
            metrics_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(metrics_lines), 1)
            row = json.loads(metrics_lines[0])
            self.assertIn("phys_skip_weights", row)
            self.assertIn("phys_skip_anchor_loss", row)
            pw = row["phys_skip_weights"]
            for k in ("lambda_mj_h", "lambda_mj_j", "lambda_helix", "lambda_sheet", "lambda_pos_phi"):
                self.assertIn(k, pw)
                self.assertGreater(float(pw[k]), 0.0)
            self.assertGreaterEqual(float(row["phys_skip_anchor_loss"]), 0.0)

    def test_validate_v2_resume_compat_rejects_blosum_pca4_mismatch(self) -> None:
        cfg_off = EvoTowerV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4, use_blosum_pca4_edge=False
        )
        cfg_on = EvoTowerV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4, use_blosum_pca4_edge=True
        )
        t_cfg = V2TrainConfig(tower_kind=IndependentTowerKind.EVO_V6, val_fold=1, epochs=2, amp="none")
        ckpt = {
            "model_arch": EVO_V6_MODEL_ARCH,
            "tower_kind": IndependentTowerKind.EVO_V6.value,
            "select_metric_name": t_cfg.resolved_select_metric.value,
            "model_config": cfg_off.to_dict(),
            "train_config": t_cfg.to_dict(),
        }
        # Matching config passes
        validate_v2_resume_compat(ckpt, cfg_off, t_cfg)
        # Mismatched use_blosum_pca4_edge fails closed
        with self.assertRaisesRegex(ValueError, "use_blosum_pca4_edge"):
            validate_v2_resume_compat(ckpt, cfg_on, t_cfg)

    def test_dev_panel_megascale_epistasis_denovo_and_sibling_fallback(self) -> None:
        from vep_train.constants import AA_ALPHABET
        from vep_train.dataset import PvvshdCorpus

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create sibling vep_disjoint_dev_v4_oof/pvvshd04 and vep_disjoint_dev_v5_oof (WITHOUT pvvshd04!)
            v4_shd = root / "vep_disjoint_dev_v4_oof" / "pvvshd04"
            _write_synthetic_pvvshd04_corpus(v4_shd)

            # Inspect 2 accessions from synthetic corpus
            with PvvshdCorpus(v4_shd) as corp:
                v0 = corp[0]
                v1 = corp[1]
                acc0, seq0 = v0.accession, "".join(AA_ALPHABET[int(a)] for a in v0.aa_u8)
                acc1, seq1 = v1.accession, "".join(AA_ALPHABET[int(a)] for a in v1.aa_u8)

            dev5 = root / "vep_disjoint_dev_v5_oof"
            dev5.mkdir(parents=True)
            (dev5 / "manifest.json").write_text(json.dumps({"schema_version": "TEST"}), encoding="utf-8")
            with (dev5 / "dev_proteins.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([
                    "accession", "axis", "gene_or_protein", "uniprot_ac", "seq_len", "has_3d", "has_msa",
                    "pvvshd01_fold", "is_fold_held_out", "max_id_to_train_folds", "is_unseen_strict", "max_id_to_proteingym",
                ])
                w.writerow([acc0, "s669", "P0", "P00001", len(seq0), 1, 1, "val_fold_1", 1, 0.1, 1, 0.1])
                w.writerow([acc1, "megascale_disjoint", "DN1", "DN0001", len(seq1), 1, 0, "val_fold_1", 1, 0.1, 1, 0.1])
            with (dev5 / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
                alt0 = "A" if seq0[1] != "A" else "V"
                alt1 = "G" if seq0[2] != "G" else "L"
                w.writerow([acc0, seq0[1], 2, alt0, -1.2])
                w.writerow([acc0, seq0[2], 3, alt1, 0.5])
            with (dev5 / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
            with (dev5 / "megascale_disjoint_subs.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "domain_origin", "n_muts", "mutant", "ddg_ml"])
                a0 = "A" if seq1[1] != "A" else "V"
                a1 = "G" if seq1[3] != "G" else "L"
                a2 = "D" if seq1[5] != "D" else "K"
                w.writerow([acc1, "de_novo", 1, f"{seq1[1]}2{a0}", -1.5])
                w.writerow([acc1, "de_novo", 1, f"{seq1[3]}4{a1}", 0.2])
                w.writerow([acc1, "de_novo", 2, f"{seq1[1]}2{a0}:{seq1[3]}4{a1}", -2.0])
                w.writerow([acc1, "de_novo", 2, f"{seq1[1]}2{a0}:{seq1[5]}6{a2}", -0.4])

            s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4)
            # Auto-fallback from dev5/pvvshd04 -> ../vep_disjoint_dev_v4_oof/pvvshd04
            panel = preload_v2_dev_panel(dev5, tower_kind=IndependentTowerKind.STRUCT_3D, model_cfg=s3d_cfg)
            self.assertIn(acc1, panel.megascale_subs)
            model = Struct3dTowerV4(s3d_cfg).eval()
            ev = evaluate_preloaded_v2_dev_panel(model, panel, device=torch.device("cpu"))
            self.assertIn("megascale", ev)
            ms = ev["megascale"]
            self.assertEqual(ms["denovo"]["num_domains"], 1)
            self.assertEqual(ms["singles"]["num_variants"], 2)
            self.assertEqual(ms["doubles"]["num_variants"], 2)
            self.assertIsNotNone(ms["denovo"]["spearman_per_protein_mean"])
            self.assertIsNotNone(ms["doubles"]["spearman_per_protein_mean"])

    def test_evo_v6_packed_compile_zero_recompiles(self) -> None:
        """Verify EvoTowerV6 packed forward does not specialize on concrete P (pair_e_fwd.shape[0])."""
        import torch._dynamo as dynamo
        from torch._dynamo.utils import counters

        torch.manual_seed(41)
        cfg = EvoTowerV6Config.for_hidden_dim(
            hidden_dim=32,
            num_layers=2,
            k_neighbors=8,
            j_low_rank=4,
            hopfield_rank=4,
            use_blosum_pca4_edge=True,
        )
        model = EvoTowerV6(cfg).eval()
        # Build 5 packed batches with strictly distinct canonical pair counts P (all >= 2 proteins)
        batches = []
        p_counts = set()
        for b_idx, n_prots in enumerate((2, 3, 4, 5, 6)):
            smps = [
                build_synthetic_evo_v6_sample(cfg.to_dict(), seed=500 + b_idx * 10 + j)
                for j in range(n_prots)
            ]
            bp = collate_evo_v6_packed(smps, pad_multiple=16)
            p_counts.add(int(bp["pair_e_fwd"].shape[0]))
            batches.append(bp)
        self.assertEqual(len(p_counts), 5, f"Expected 5 distinct P counts, got {p_counts}")

        dynamo.reset()
        compiled = torch.compile(model, backend="eager", dynamic=True)
        with torch.no_grad():
            _ = compiled(batches[0], return_aux=False, materialize_dense_j=False)
            frames_after_warmup = int(counters["frames"]["total"])
            graphs_after_warmup = int(counters["stats"]["unique_graphs"])

            for bp in batches[1:]:
                out_c = compiled(bp, return_aux=False, materialize_dense_j=False)
                out_e = model(bp, return_aux=False, materialize_dense_j=False)
                self.assertLess(float(torch.max(torch.abs(out_c.h_i - out_e.h_i)).item()), 1e-5)
                self.assertLess(float(torch.max(torch.abs(out_c.j_c_p - out_e.j_c_p)).item()), 1e-5)

            frames_final = int(counters["frames"]["total"])
            graphs_final = int(counters["stats"]["unique_graphs"])
            graph_breaks = dict(counters["graph_break"])

        self.assertEqual(graph_breaks, {}, f"Unexpected Dynamo graph breaks: {graph_breaks}")
        self.assertEqual(
            frames_final,
            frames_after_warmup,
            f"Unexpected Dynamo recompiles across packed batches with distinct P: "
            f"frames {frames_after_warmup} -> {frames_final}",
        )
        self.assertEqual(
            graphs_final,
            graphs_after_warmup,
            f"Unexpected new unique graphs across packed batches with distinct P: "
            f"{graphs_after_warmup} -> {graphs_final}",
        )


if __name__ == "__main__":
    unittest.main()
