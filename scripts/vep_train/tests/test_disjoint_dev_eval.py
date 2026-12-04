# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & parity tests for `eval_disjoint_dev.py` (both zero-PyTorch `.pvvep` and `.pt`)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from vep_train.constants import AA_ALPHABET
from vep_train.eval_disjoint_dev import (
    ClinVarMutation,
    S669Mutation,
    _evaluate_clinvar_slice,
    _evaluate_s669_slice,
    compute_auprc_numpy,
    compute_auroc_numpy,
    compute_pearson_numpy,
    compute_rmse_numpy,
    compute_spearman_numpy,
    compute_zscore_rmse_numpy,
    evaluate_disjoint_dev,
)
from vep_train.tests.test_dataset import _write_synthetic_shard

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestPureNumpyMetrics(unittest.TestCase):
    def test_zero_torch_import_isolation(self) -> None:
        """Importing `vep_train.eval_disjoint_dev` must NOT import `torch` at top level."""
        code = (
            "import sys; import vep_train.eval_disjoint_dev; "
            "assert 'torch' not in sys.modules, 'torch unexpectedly imported'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_spearman_and_pearson_exact_with_ties(self) -> None:
        x = np.array([1.0, 2.0, 2.0, 4.0, 5.0])
        y = np.array([10.0, 20.0, 20.0, 40.0, 50.0])
        self.assertAlmostEqual(compute_spearman_numpy(x, y), 1.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(compute_pearson_numpy(x, y), 1.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(compute_spearman_numpy(x, -y), -1.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(compute_zscore_rmse_numpy(x, y), 0.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(compute_zscore_rmse_numpy(x, -y), 2.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(
            compute_rmse_numpy(np.array([1.0, 3.0]), np.array([1.0, 5.0])),  # type: ignore[arg-type]
            np.sqrt(2.0),
            places=12,
        )
        # Constant vector -> None
        self.assertIsNone(compute_spearman_numpy(np.ones(5), y))
        self.assertIsNone(compute_pearson_numpy(np.ones(5), y))

    def test_auroc_and_auprc_exact_with_ties(self) -> None:
        labels = np.array([0, 0, 1, 1])
        perfect = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(compute_auroc_numpy(perfect, labels), 1.0, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(compute_auprc_numpy(perfect, labels), 1.0, places=12)  # type: ignore[arg-type]
        # All tied -> AUROC = 0.5, AUPRC = prevalence = 0.5
        tied = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(compute_auroc_numpy(tied, labels), 0.5, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(compute_auprc_numpy(tied, labels), 0.5, places=12)  # type: ignore[arg-type]
        # Inverted -> AUROC = 0.0
        self.assertAlmostEqual(compute_auroc_numpy(-perfect, labels), 0.0, places=12)  # type: ignore[arg-type]
        # Degenerate single-class -> None
        self.assertIsNone(compute_auroc_numpy(perfect, np.ones(4)))
        self.assertIsNone(compute_auprc_numpy(perfect, np.zeros(4)))

    def test_wt_mismatch_fails_closed(self) -> None:
        aa_u8 = np.array([0, 1, 2, 3], dtype=np.uint8)  # A, C, D, E
        de = np.zeros((4, 20), dtype=np.float32)
        smap = {"s669:testA": (de, aa_u8), "clinvar:G1:P00001": (de, aa_u8)}
        with self.assertRaises(ValueError):
            _evaluate_s669_slice(
                [S669Mutation("s669:testA", "W", 1, "C", -1.0)],
                smap,
                {"s669:testA"},
            )
        with self.assertRaises(ValueError):
            _evaluate_clinvar_slice(
                [ClinVarMutation("clinvar:G1:P00001", "G1", "W", 2, "A", 1, 2)],
                smap,
                {"clinvar:G1:P00001"},
            )


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestDisjointDevEndToEndParity(unittest.TestCase):
    def test_pvvep_vs_pytorch_checkpoint_3regime_parity_and_ema_default(self) -> None:
        import torch

        from vep_train.dataset import PvvshdCorpus
        from vep_train.export_pvvep import export_pvvep_binary
        from vep_train.model import VepModelConfig, VepPottsGnn

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = root / "pvvshd01"
            shard_dir.mkdir()
            entry = _write_synthetic_shard(shard_dir, "shard_000.pvvshd", [1, 1])
            (shard_dir / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}),
                encoding="utf-8",
            )

            # Read actual sequences/accessions from synthetic shard to build matching dev panel
            recs: list[tuple[str, str]] = []
            with PvvshdCorpus(shard_dir) as corpus:
                for i in range(len(corpus)):
                    v = corpus[i]
                    seq = "".join(AA_ALPHABET[int(c)] for c in v.aa_u8.tolist())
                    recs.append((v.accession, seq))
                    del v
            self.assertGreaterEqual(len(recs), 2)
            acc_s669, seq_s669 = recs[0]
            acc_clin, seq_clin = recs[1]

            # Write dev_proteins.csv, s669_disjoint.csv, clinvar_disjoint_50.csv, manifest.json
            with (root / "dev_proteins.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([
                    "accession", "axis", "gene_or_protein", "uniprot_ac", "seq_len", "n_variants",
                    "has_3d", "modality", "p3d_acc", "coord_coverage",
                    "has_msa", "msa_source", "msa_depth_full", "n_eff_full",
                    "u30_cid", "sprot_cid", "pvvshd01_fold", "is_fold_held_out",
                    "max_id_to_train_folds", "is_unseen_strict",
                    "max_id_to_proteingym", "best_pg_hit",
                ])
                w.writerow([
                    acc_s669, "s669", "SYN1A", "P00001", len(seq_s669), 4,
                    1, "Experimental", "SYN1_A", "1.0", 1, "UniRef30", 50, "20.0",
                    100, 10, "fold_1_val", 1, "0.12", 1, "0.15", "",
                ])
                w.writerow([
                    acc_clin, "clinvar", "SYNG", "P00002", len(seq_clin), 4,
                    1, "AlphaFold", "P00002", "1.0", 1, "UniRef30", 50, "20.0",
                    101, 11, "train_fold_0", 0, "0.95", 0, "0.10", "",
                ])

            with (root / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
                for pos1, ddg in [(1, -2.5), (2, -1.0), (3, 0.2), (4, 1.4)]:
                    wt = seq_s669[pos1 - 1]
                    mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 1) % 20]
                    w.writerow([acc_s669, wt, pos1, mut, ddg])

            with (root / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
                for pos1, lab in [(1, 1), (2, 1), (3, 0), (4, 0)]:
                    wt = seq_clin[pos1 - 1]
                    mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 2) % 20]
                    w.writerow([acc_clin, "SYNG", wt, pos1, mut, lab, 2])

            (root / "manifest.json").write_text(
                json.dumps({
                    "schema_version": "VEP_DISJOINT_DEV_MANIFEST_V1",
                    "pvvshd01_shards_dir": "pvvshd01",
                    "max_id_to_proteingym_overall": 0.15,
                    "sign_conventions": {},
                }),
                encoding="utf-8",
            )

            # Create tiny random-init checkpoint with distinct EMA vs raw weights
            torch.manual_seed(7)
            cfg = VepModelConfig(
                hidden_dim=16,
                msg_dim=32,
                ffn_dim=32,
                j_head_hidden=16,
                global_ctx_bottleneck=16,
                num_layers=1,
                k_neighbors=8,
            )
            model = VepPottsGnn(cfg)
            raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema_sd = {k: (v.detach().clone() * 0.5 + 0.01) for k, v in model.state_dict().items()}
            ckpt_path = root / "tiny_best.pt"
            torch.save(
                {
                    "epoch": 1,
                    "global_step": 10,
                    "model_config": cfg.to_dict(),
                    "model_state_dict": raw_sd,
                    "ema_state_dict": ema_sd,
                },
                ckpt_path,
            )

            pvvep_path = root / "tiny_best.pvvep"
            export_pvvep_binary([ckpt_path], pvvep_path)

            preds_csv = root / "preds.csv"
            rep_pvvep = evaluate_disjoint_dev(
                dev_dir=root, pvvep_path=pvvep_path, out_preds_csv=preds_csv
            )
            rep_pt_ema = evaluate_disjoint_dev(
                dev_dir=root, checkpoint_path=ckpt_path, device="cpu", amp="none"
            )
            rep_pt_raw = evaluate_disjoint_dev(
                dev_dir=root, checkpoint_path=ckpt_path, use_raw_weights=True, device="cpu", amp="none"
            )

            self.assertEqual(rep_pt_ema["model"]["weights_source"], "ema")
            self.assertEqual(rep_pt_raw["model"]["weights_source"], "raw")
            self.assertEqual(rep_pvvep["bimodal_cohort_counts"]["s669_unseen_strict_30pct"], 1)
            self.assertEqual(rep_pvvep["bimodal_cohort_counts"]["clinvar_unseen_strict_30pct"], 0)

            # Verify exact metric parity between zero-PyTorch .pvvep and PyTorch EMA .pt across all 3 regimes
            for r_name in ("3d_plus_msa", "3d_only", "msa_only"):
                s_np = rep_pvvep["regimes"][r_name]["s669"]["all"]
                s_pt = rep_pt_ema["regimes"][r_name]["s669"]["all"]
                self.assertEqual(s_np["num_mutations"], 4)
                self.assertAlmostEqual(s_np["pearson_pooled"], s_pt["pearson_pooled"], places=4)
                self.assertAlmostEqual(s_np["spearman_pooled"], s_pt["spearman_pooled"], places=4)

                c_np = rep_pvvep["regimes"][r_name]["clinvar_disjoint_50"]["all"]
                c_pt = rep_pt_ema["regimes"][r_name]["clinvar_disjoint_50"]["all"]
                self.assertEqual(c_np["num_variants"], 4)
                self.assertAlmostEqual(c_np["auroc_pooled"], c_pt["auroc_pooled"], places=4)
                self.assertAlmostEqual(c_np["auprc_pooled"], c_pt["auprc_pooled"], places=4)

            # Verify predictions CSV has exact header + 8 variant rows (4 S669 + 4 ClinVar)
            with preds_csv.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 8)


if __name__ == "__main__":
    unittest.main()
