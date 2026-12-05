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
    compute_v12_gate,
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

    def _make_regime_results(
        self,
        *,
        s669_all_dual: float | None = 0.60,
        s669_all_3d: float | None = 0.50,
        s669_hi_dual: float | None = 0.65,
        s669_hi_3d: float | None = 0.52,
        s669_strict_3d: float | None = 0.55,
        clin_all_dual: float | None = 0.88,
        clin_all_3d: float | None = 0.80,
        clin_strict_3d: float | None = 0.78,
        hi_count: int = 10,
    ) -> dict:
        def _s669(sp: float | None, n_p: int = 10, n_m: int = 40) -> dict:
            return {
                "num_proteins": n_p,
                "num_mutations": n_m,
                "spearman_per_protein_mean": sp,
            }

        def _clin(auc: float | None, n_g: int = 10, n_v: int = 40) -> dict:
            return {
                "num_genes": n_g,
                "num_variants": n_v,
                "auroc_per_gene_mean": auc,
            }

        return {
            "3d_plus_msa": {
                "s669": {
                    "all": _s669(s669_all_dual),
                    "high_neff": _s669(s669_hi_dual, n_p=hi_count, n_m=hi_count * 4),
                    "unseen_strict_30pct": _s669(0.58),
                },
                "clinvar_disjoint_50": {
                    "all": _clin(clin_all_dual),
                    "unseen_strict_30pct": _clin(0.84),
                },
            },
            "3d_only": {
                "s669": {
                    "all": _s669(s669_all_3d),
                    "high_neff": _s669(s669_hi_3d, n_p=hi_count, n_m=hi_count * 4),
                    "unseen_strict_30pct": _s669(s669_strict_3d),
                },
                "clinvar_disjoint_50": {
                    "all": _clin(clin_all_3d),
                    "unseen_strict_30pct": _clin(clin_strict_3d),
                },
            },
        }

    def test_v12_gate_core_optional_not_provided_and_full_promotion_pass(self) -> None:
        cand = self._make_regime_results()
        base = {
            "regimes": self._make_regime_results(
                s669_all_dual=0.55,
                s669_strict_3d=0.56,  # cand 0.55 -> delta -0.01 (within 0.02 tolerance)
                clin_all_dual=0.84,
                clin_strict_3d=0.79,  # cand 0.78 -> delta -0.01 (within 0.02 tolerance)
            )
        }
        ev_pass = {"monotonicity_gate": {"passed": True}}

        # Without optional inputs: core passes, optional checks are "not_provided", full_promotion fails closed
        g_core = compute_v12_gate(cand)
        self.assertTrue(g_core["core_passed"])
        self.assertIsNone(g_core["baseline_passed"])
        self.assertIsNone(g_core["monotonicity_passed"])
        self.assertFalse(g_core["full_promotion_passed"])
        self.assertFalse(g_core["passed"])
        self.assertEqual(g_core["checks"]["baseline_s669_all_dual_beats"]["status"], "not_provided")
        self.assertEqual(g_core["checks"]["eval_monotonicity_gate"]["status"], "not_provided")

        # With both optional inputs passing: full promotion passes
        g_full = compute_v12_gate(cand, baseline_report=base, eval_report=ev_pass)
        self.assertTrue(g_full["core_passed"])
        self.assertTrue(g_full["baseline_passed"])
        self.assertTrue(g_full["monotonicity_passed"])
        self.assertTrue(g_full["full_promotion_passed"])
        self.assertTrue(g_full["passed"])
        for ck in g_full["checks"].values():
            self.assertEqual(ck["status"], "pass")

    def test_v12_gate_fail_closed_on_empty_none_nan_regression_and_mono_fail(self) -> None:
        base = {"regimes": self._make_regime_results(s669_all_dual=0.55, clin_all_dual=0.84)}
        ev_pass = {"monotonicity_gate": {"passed": True}}

        # Empty high_neff stratum -> fails closed
        g_empty = compute_v12_gate(self._make_regime_results(hi_count=0), baseline_report=base, eval_report=ev_pass)
        self.assertEqual(g_empty["checks"]["s669_high_neff_dual_beats_3d"]["status"], "fail")
        self.assertFalse(g_empty["core_passed"])
        self.assertFalse(g_empty["full_promotion_passed"])

        # None / NaN / Inf metrics -> fail closed without raising
        for bad_val in (None, float("nan"), float("inf")):
            g_bad = compute_v12_gate(
                self._make_regime_results(s669_all_dual=bad_val),
                baseline_report=base,
                eval_report=ev_pass,
            )
            self.assertEqual(g_bad["checks"]["s669_all_dual_beats_3d"]["status"], "fail")
            self.assertFalse(g_bad["core_passed"])
            self.assertFalse(g_bad["passed"])

        # 3D-only unseen_strict regression > 0.02 -> fails closed
        g_reg = compute_v12_gate(
            self._make_regime_results(s669_strict_3d=0.50),  # base is 0.55 -> -0.05 > 0.02
            baseline_report=base,
            eval_report=ev_pass,
        )
        self.assertEqual(g_reg["checks"]["baseline_s669_3d_only_unseen_strict_no_regression"]["status"], "fail")
        self.assertFalse(g_reg["baseline_passed"])
        self.assertFalse(g_reg["full_promotion_passed"])

        # Monotonicity gate False or missing -> fails closed
        for bad_ev in ({"monotonicity_gate": {"passed": False}}, {"monotonicity_gate": {"passed": None}}, {}):
            g_mono = compute_v12_gate(self._make_regime_results(), baseline_report=base, eval_report=bad_ev)
            self.assertEqual(g_mono["checks"]["eval_monotonicity_gate"]["status"], "fail")
            self.assertFalse(g_mono["monotonicity_passed"])
            self.assertFalse(g_mono["full_promotion_passed"])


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

            # Verify S669 high_neff slice and v12_gate keys are always emitted (fail-closed when high_neff empty)
            self.assertIn("high_neff", rep_pvvep["regimes"]["3d_plus_msa"]["s669"])
            self.assertEqual(rep_pvvep["bimodal_cohort_counts"]["s669_high_neff"], 0)
            self.assertIn("v12_gate", rep_pvvep)
            self.assertEqual(
                rep_pvvep["v12_gate"]["checks"]["s669_high_neff_dual_beats_3d"]["status"],
                "fail",
            )
            self.assertEqual(
                rep_pvvep["v12_gate"]["checks"]["baseline_s669_all_dual_beats"]["status"],
                "not_provided",
            )
            self.assertFalse(rep_pvvep["v12_gate"]["full_promotion_passed"])

            # Verify --baseline-json / --eval-json wiring & high_neff stratum with n_eff_full >= 32.0
            from vep_train.tests.test_v12_invariants import _make_rich_sample_shard

            hi_root = root / "hi_neff_dev"
            (hi_root / "pvvshd01").mkdir(parents=True)
            _make_rich_sample_shard(hi_root / "pvvshd01", fold_ids=[1, 1], n_eff_full=64.0, seq_len=36)
            hi_recs: list[tuple[str, str]] = []
            with PvvshdCorpus(hi_root / "pvvshd01") as corpus:
                for i in range(len(corpus)):
                    v = corpus[i]
                    seq = "".join(AA_ALPHABET[int(c)] for c in v.aa_u8.tolist())
                    hi_recs.append((v.accession, seq))
                    del v
            with (hi_root / "dev_proteins.csv").open("w", newline="", encoding="utf-8") as fh:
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
                    hi_recs[0][0], "s669", "HI1", "P10001", len(hi_recs[0][1]), 4,
                    1, "Experimental", "HI1_A", "1.0", 1, "UniRef30", 80, "64.0",
                    100, 10, "fold_1_val", 1, "0.10", 1, "0.10", "",
                ])
                w.writerow([
                    hi_recs[1][0], "clinvar", "HIG", "P10002", len(hi_recs[1][1]), 4,
                    1, "AlphaFold", "P10002", "1.0", 1, "UniRef30", 80, "64.0",
                    101, 11, "fold_1_val", 1, "0.10", 1, "0.10", "",
                ])
            with (hi_root / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
                for pos1, ddg in [(1, -2.5), (2, -1.0), (3, 0.2), (4, 1.4)]:
                    wt = hi_recs[0][1][pos1 - 1]
                    mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 1) % 20]
                    w.writerow([hi_recs[0][0], wt, pos1, mut, ddg])
            with (hi_root / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
                for pos1, lab in [(1, 1), (2, 1), (3, 0), (4, 0)]:
                    wt = hi_recs[1][1][pos1 - 1]
                    mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 2) % 20]
                    w.writerow([hi_recs[1][0], "HIG", wt, pos1, mut, lab, 2])
            (hi_root / "manifest.json").write_text(
                json.dumps({
                    "schema_version": "VEP_DISJOINT_DEV_MANIFEST_V1",
                    "pvvshd01_shards_dir": "pvvshd01",
                    "max_id_to_proteingym_overall": 0.10,
                    "sign_conventions": {},
                }),
                encoding="utf-8",
            )
            base_json = hi_root / "baseline.json"
            base_json.write_text(json.dumps(rep_pvvep), encoding="utf-8")
            eval_json = hi_root / "eval.json"
            eval_json.write_text(json.dumps({"monotonicity_gate": {"passed": True}}), encoding="utf-8")
            rep_hi = evaluate_disjoint_dev(
                dev_dir=hi_root,
                pvvep_path=pvvep_path,
                baseline_json=base_json,
                eval_json=eval_json,
            )
            self.assertEqual(rep_hi["bimodal_cohort_counts"]["s669_high_neff"], 1)
            self.assertEqual(rep_hi["regimes"]["3d_plus_msa"]["s669"]["high_neff"]["num_mutations"], 4)
            self.assertEqual(rep_hi["v12_gate"]["checks"]["eval_monotonicity_gate"]["status"], "pass")
            self.assertNotEqual(
                rep_hi["v12_gate"]["checks"]["baseline_s669_all_dual_beats"]["status"],
                "not_provided",
            )


if __name__ == "__main__":
    unittest.main()
