# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for `eval_disjoint_dev.py` v2.1 upgrades:
  - `V2FusionMode.C3D_GATED_ADDITIVE` fusion & confidence-weighted RMS parity
  - Mechanistic `PM-07` (`r_h_gnn_vs_skips`, `j_rms_share`, RMS breakdown) diagnostics
  - Mechanistic `PM-08` IDR-vs-domain `ΔE` calibration on multi-domain AFDB IDR ClinVar genes
  - `vep_disjoint_dev_v2` loader/evaluator (`clinvar_v2_idr`, `mavedb_dms_v2`, `DevV2GateVerdict`)
  - Python 3.10 AST compatibility & zero top-level `torch` import isolation
"""

from __future__ import annotations

import ast
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from vep_train.constants import AA_ALPHABET, AuxPresenceFlags, StructureModality
from vep_train.dataset import PvvshdCorpus
from vep_train.eval_disjoint_dev import (
    ClinVarV2Mutation,
    DevV2GateVerdict,
    MaveDbMutation,
    _evaluate_mavedb_slice,
    _evaluate_pm08_idr_calibration,
    _print_summary_table,
    compute_dev_v2_stage1_gate,
    evaluate_disjoint_dev,
    load_disjoint_dev_dataset,
)
from vep_train.tests.test_pvvshd02 import _write_synthetic_v2_shard

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _build_synthetic_v2_dev_dir(root: Path) -> Path:
    """Builds a self-contained synthetic `vep_disjoint_dev_v2` directory with:
      - 1 Experimental S669 protein (`V2S669_000`)
      - 1 AFDB multi-domain IDR ClinVar protein (`V2IDR__100`, half pLDDT=35, half pLDDT=95)
      - 1 AFDB globular net-new ClinVar protein (`V2CLIN_200`, all pLDDT=92)
      - 1 Experimental MaveDB DMS protein (`V2MAVE_300`)
    """
    root.mkdir(parents=True, exist_ok=True)
    shard_dir = root / "pvvshd02"
    shard_dir.mkdir(parents=True, exist_ok=True)

    def _make_mutator(new_acc: bytes, *, is_afdb: bool, idr_split: bool = False):
        def _mut(d: dict) -> None:
            raw = bytearray(bytes(d["accession_bytes"]))
            s0 = int(d["accession_offsets"][0])
            e0 = int(d["accession_offsets"][1])
            assert len(new_acc) == (e0 - s0), f"len mismatch: {len(new_acc)} vs {e0 - s0}"
            raw[s0:e0] = new_acc
            d["accession_bytes"] = np.frombuffer(bytes(raw), dtype=np.uint8).copy()
            d["records"]["n_eff_tier_f16"][0, :] = np.float16(64.0)
            if is_afdb:
                d["records"]["modality"][0] = np.uint8(int(StructureModality.ALPHAFOLD))
                q = d["coord_qual_f16"].copy()
                seq_len = int(d["records"]["seq_len"][0])
                if idr_split:
                    half = seq_len // 2
                    q[:half] = np.float16(35.0)
                    q[half:seq_len] = np.float16(95.0)
                else:
                    q[:seq_len] = np.float16(92.0)
                d["coord_qual_f16"] = q
        return _mut

    entries = [
        _write_synthetic_v2_shard(
            shard_dir, "shard_v2_000.pvvshd", fold_ids=[1],
            mutate=_make_mutator(b"V2S669_0000", is_afdb=False), shard_index=0,
        ),
        _write_synthetic_v2_shard(
            shard_dir, "shard_v2_001.pvvshd", fold_ids=[1],
            mutate=_make_mutator(b"V2IDR__1000", is_afdb=True, idr_split=True), shard_index=1,
        ),
        _write_synthetic_v2_shard(
            shard_dir, "shard_v2_002.pvvshd", fold_ids=[1],
            mutate=_make_mutator(b"V2CLIN_2000", is_afdb=True, idr_split=False), shard_index=2,
        ),
        _write_synthetic_v2_shard(
            shard_dir, "shard_v2_003.pvvshd", fold_ids=[1],
            mutate=_make_mutator(b"V2MAVE_3000", is_afdb=False), shard_index=3,
        ),
    ]
    (shard_dir / "manifest.json").write_text(
        json.dumps({"format_version": 2, "shards": entries}),
        encoding="utf-8",
    )

    seqs: dict[str, str] = {}
    with PvvshdCorpus(shard_dir) as corpus:
        for i in range(len(corpus)):
            v = corpus[i]
            fl = int(v.record["aux_flags"])
            assert (fl & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
            assert (fl & int(AuxPresenceFlags.HAS_MSA)) != 0
            seqs[v.accession] = "".join(AA_ALPHABET[int(c)] for c in v.aa_u8.tolist())
            del v

    acc_s669 = "V2S669_0000"
    acc_idr = "V2IDR__1000"
    acc_netnew = "V2CLIN_2000"
    acc_mave = "V2MAVE_3000"

    with (root / "dev_proteins.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "accession", "axis", "gene_or_protein", "uniprot_ac", "seq_len",
            "has_3d", "has_msa", "pvvshd01_fold", "is_fold_held_out",
            "max_id_to_train_folds", "is_unseen_strict", "max_id_to_proteingym",
        ])
        w.writerow([acc_s669, "s669", "S669_A", "P10001", len(seqs[acc_s669]), 1, 1, "fold_1_val", 1, "0.10", 1, "0.12"])
        w.writerow([acc_idr, "clinvar", "IDR_G1", "P10002", len(seqs[acc_idr]), 1, 1, "fold_1_val", 1, "0.10", 1, "0.15"])
        w.writerow([acc_netnew, "clinvar_v2", "NEW_G2", "P10003", len(seqs[acc_netnew]), 1, 1, "unannotated_v2", 0, "1.0", 0, "0.18"])
        w.writerow([acc_mave, "mavedb_dms", "MAVE_T1", "P10004", len(seqs[acc_mave]), 1, 1, "unannotated_v2", 0, "1.0", 0, "0.14"])

    with (root / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
        for pos1, ddg in [(2, -2.5), (3, -1.0), (4, 0.2), (5, 1.4)]:
            wt = seqs[acc_s669][pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 1) % 20]
            w.writerow([acc_s669, wt, pos1, mut, ddg])

    # ClinVar v1 (just the IDR gene)
    L_idr = len(seqs[acc_idr])
    half = L_idr // 2
    idr_muts = [
        (2, 0),          # benign in low-pLDDT IDR
        (3, 0),          # benign in low-pLDDT IDR
        (half + 2, 1),   # pathogenic in high-pLDDT structured domain
        (half + 3, 1),   # pathogenic in high-pLDDT structured domain
    ]
    with (root / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
        for pos1, lab in idr_muts:
            wt = seqs[acc_idr][pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 2) % 20]
            w.writerow([acc_idr, "IDR_G1", wt, pos1, mut, lab, 2])

    # ClinVar v2 (IDR gene in_v1=1 + net-new gene in_v1=0)
    with (root / "clinvar_v2_idr.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "accession", "gene", "uniprot_ac", "wt_aa", "pos_1based", "mut_aa",
            "label", "star_tier", "in_v1_clinvar_50", "is_multi_domain_idr", "seq_len",
        ])
        for pos1, lab in idr_muts:
            wt = seqs[acc_idr][pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 2) % 20]
            w.writerow([acc_idr, "IDR_G1", "P10002", wt, pos1, mut, lab, 2, 1, 1, L_idr])
        for pos1, lab in [(2, 1), (3, 1), (4, 0), (5, 0)]:
            wt = seqs[acc_netnew][pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 3) % 20]
            w.writerow([acc_netnew, "NEW_G2", "P10003", wt, pos1, mut, lab, 2, 0, 0, len(seqs[acc_netnew])])

    # MaveDB DMS v2
    with (root / "mavedb_dms_v2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "accession", "urn", "target_name", "license_spdx",
            "wt_aa", "pos_1based", "mut_aa", "score_raw", "fitness_score", "orientation_sign",
        ])
        for pos1, fit in [(2, -1.8), (3, -0.7), (4, 0.1), (5, 0.9), (6, 1.5)]:
            wt = seqs[acc_mave][pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 4) % 20]
            w.writerow([acc_mave, "urn:mavedb:00009999-a-1", "MAVE_T1", "CC0-1.0", wt, pos1, mut, fit, fit, 1])

    manifest_v2 = {
        "schema_version": "VEP_DISJOINT_DEV_MANIFEST_V2",
        "strictly_non_proteingym": True,
        "max_id_to_proteingym_overall": 0.18,
        "pvvshd01_shards_dir": "pvvshd02",
        "pvvshd02_shards_dir": "pvvshd02",
        "sign_conventions": {},
    }
    (root / "manifest_v2.json").write_text(json.dumps(manifest_v2), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(manifest_v2), encoding="utf-8")
    return root


class TestEvalDisjointDevV2PureNumpy(unittest.TestCase):
    def test_zero_torch_import_and_py310_ast(self) -> None:
        code = (
            "import sys; import vep_train.eval_disjoint_dev; "
            "assert 'torch' not in sys.modules, 'torch unexpectedly imported'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        eval_path = Path(__file__).resolve().parent.parent / "eval_disjoint_dev.py"
        src = eval_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(eval_path), feature_version=(3, 10))

    def test_mavedb_slice_scoring_and_wt_mismatch_fail_closed(self) -> None:
        aa_u8 = np.array([0, 1, 2, 3], dtype=np.uint8)  # A, C, D, E
        de = np.zeros((4, 20), dtype=np.float32)
        de[0, 1] = -2.0
        de[1, 2] = -0.5
        de[2, 3] = 0.5
        de[3, 0] = 2.0
        smap = {"mavedb:0001": (de, aa_u8)}
        muts = [
            MaveDbMutation("mavedb:0001", "urn:mavedb:0001", "T1", "CC0-1.0", "A", 1, "C", -1.5, 1),
            MaveDbMutation("mavedb:0001", "urn:mavedb:0001", "T1", "CC0-1.0", "C", 2, "D", -0.2, 1),
            MaveDbMutation("mavedb:0001", "urn:mavedb:0001", "T1", "CC0-1.0", "D", 3, "E", 0.3, 1),
            MaveDbMutation("mavedb:0001", "urn:mavedb:0001", "T1", "CC0-1.0", "E", 4, "A", 1.2, 1),
        ]
        res = _evaluate_mavedb_slice(muts, smap, {"mavedb:0001"})
        self.assertEqual(res["num_assays"], 1)
        self.assertEqual(res["num_variants"], 4)
        self.assertAlmostEqual(res["spearman_per_assay_mean"], 1.0, places=12)
        self.assertAlmostEqual(res["spearman_pooled"], 1.0, places=12)

        # WT mismatch fails closed
        bad = [MaveDbMutation("mavedb:0001", "urn:mavedb:0001", "T1", "CC0-1.0", "W", 1, "C", -1.0, 1)]
        with self.assertRaises(ValueError):
            _evaluate_mavedb_slice(bad, smap, {"mavedb:0001"})

    def test_pm08_idr_calibration_detects_clean_vs_inverted(self) -> None:
        aa_u8 = np.array([0, 1, 2, 3], dtype=np.uint8)
        c3d = {"g_idr": np.array([0.35, 0.40, 0.92, 0.95], dtype=np.float32)}
        muts = [
            ClinVarV2Mutation("g_idr", "G1", "A", 1, "C", 0, 2, True, True),   # benign low-pLDDT
            ClinVarV2Mutation("g_idr", "G1", "C", 2, "D", 0, 2, True, True),   # benign low-pLDDT
            ClinVarV2Mutation("g_idr", "G1", "D", 3, "E", 1, 2, True, True),   # path high-c3d
            ClinVarV2Mutation("g_idr", "G1", "E", 4, "A", 1, 2, True, True),   # path high-c3d
        ]
        # Well-calibrated: benign low-pLDDT has higher delta_e (+0.5) than pathogenic high-c3d (-2.0)
        de_good = np.zeros((4, 20), dtype=np.float32)
        de_good[0, 1] = 0.6
        de_good[1, 2] = 0.4
        de_good[2, 3] = -1.8
        de_good[3, 0] = -2.2
        cal_good = _evaluate_pm08_idr_calibration(muts, {"g_idr": (de_good, aa_u8)}, c3d, {"g_idr"})
        self.assertEqual(cal_good["num_idr_genes"], 1)
        self.assertGreater(cal_good["benign_low_minus_path_high_delta_e"], 2.0)
        self.assertAlmostEqual(cal_good["auroc_benign_low_vs_path_high"], 1.0, places=6)
        self.assertAlmostEqual(cal_good["auroc_per_gene_mean"], 1.0, places=6)

        # PM-08 inverted: benign low-pLDDT gets worse delta_e (-3.0) than pathogenic high-c3d (-0.5)
        de_bad = np.zeros((4, 20), dtype=np.float32)
        de_bad[0, 1] = -3.2
        de_bad[1, 2] = -2.8
        de_bad[2, 3] = -0.6
        de_bad[3, 0] = -0.4
        cal_bad = _evaluate_pm08_idr_calibration(muts, {"g_idr": (de_bad, aa_u8)}, c3d, {"g_idr"})
        self.assertLess(cal_bad["benign_low_minus_path_high_delta_e"], -2.0)
        self.assertAlmostEqual(cal_bad["auroc_benign_low_vs_path_high"], 0.0, places=6)

    def test_dev_v2_stage1_gate_verdict_pass_and_fail(self) -> None:
        regimes = {
            "3d_plus_msa": {
                "s669": {"all": {"num_proteins": 10, "num_mutations": 50, "spearman_per_protein_mean": 0.62, "spearman_pooled": 0.60}},
                "clinvar_disjoint_50": {"all": {"num_genes": 10, "num_variants": 50, "auroc_per_gene_mean": 0.90, "auroc_pooled": 0.89}},
                "clinvar_v2_idr": {
                    "all": {"num_genes": 20, "num_variants": 100, "auroc_per_gene_mean": 0.88, "auroc_pooled": 0.87},
                    "net_new": {"num_genes": 10, "num_variants": 50, "auroc_per_gene_mean": 0.86, "auroc_pooled": 0.85},
                    "multi_domain_idr": {"num_genes": 12, "num_variants": 60, "auroc_per_gene_mean": 0.89, "auroc_pooled": 0.88},
                },
                "mavedb_dms_v2": {"all": {"num_assays": 10, "num_variants": 5000, "spearman_per_assay_mean": 0.45, "spearman_pooled": 0.41}},
                "pm08_idr_calibration": {"auroc_benign_low_vs_path_high": 0.91},
            },
            "msa_only": {
                "s669": {"all": {"num_proteins": 10, "num_mutations": 50, "spearman_per_protein_mean": 0.50, "spearman_pooled": 0.49}},
                "clinvar_disjoint_50": {"all": {"num_genes": 10, "num_variants": 50, "auroc_per_gene_mean": 0.88, "auroc_pooled": 0.87}},
            },
        }
        base_v12 = {
            "regimes": {
                "msa_only": {
                    "s669": {"all": {"num_proteins": 10, "num_mutations": 50, "spearman_per_protein_mean": 0.45}},
                    "clinvar_disjoint_50": {"all": {"num_genes": 10, "num_variants": 50, "auroc_per_gene_mean": 0.85}},
                }
            }
        }
        base_v20 = {
            "regimes": {
                "3d_plus_msa": {
                    "clinvar_v2_idr": {
                        "multi_domain_idr": {"num_genes": 12, "num_variants": 60, "auroc_per_gene_mean": 0.84},
                    }
                }
            }
        }

        v_pass = compute_dev_v2_stage1_gate(
            regimes,
            pm07_diagnostics={"r_h_gnn_vs_skips": 0.12, "j_rms_share": 0.48},
            baseline_v12_report=base_v12,
            baseline_v20_report=base_v20,
        )
        self.assertIsInstance(v_pass, DevV2GateVerdict)
        self.assertTrue(v_pass.pm07_passed)
        self.assertTrue(v_pass.stage_passed)
        self.assertEqual(v_pass.to_dict()["stage_passed"], True)

        # PM-07 failure (v2.0 anti-correlation & high J share) fails closed
        v_fail = compute_dev_v2_stage1_gate(
            regimes,
            pm07_diagnostics={"r_h_gnn_vs_skips": -0.35, "j_rms_share": 0.77},
            baseline_v12_report=base_v12,
            baseline_v20_report=base_v20,
        )
        self.assertFalse(v_fail.pm07_passed)
        self.assertFalse(v_fail.stage_passed)
        self.assertEqual(v_fail.checks["pm07_r_h_gnn_vs_skips"]["status"], "fail")
        self.assertEqual(v_fail.checks["pm07_j_rms_share"]["status"], "fail")


@unittest.skipUnless(HAS_TORCH, "PyTorch required for PVVEP02 checkpoint tests")
class TestEvalDisjointDevV2EndToEndTorch(unittest.TestCase):
    def test_v2_dataset_c3d_gated_additive_pm07_and_pm08_end_to_end(self) -> None:
        import torch

        from vep_train.model_v2 import (
            EVO_V2_MODEL_ARCH,
            EvoTowerV2,
            EvoTowerV2Config,
            STRUCT3D_V2_MODEL_ARCH,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev_v2_dir = _build_synthetic_v2_dev_dir(root / "dev_v2")

            ds = load_disjoint_dev_dataset(dev_v2_dir)
            self.assertTrue(ds.is_v2)
            self.assertEqual(len(ds.clinvar_v2_mutations), 8)
            self.assertEqual(len(ds.mavedb_mutations), 5)

            torch.manual_seed(42)
            s_cfg = Struct3dTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, partner_k_neighbors=4)
            e_cfg = EvoTowerV2Config.for_hidden_dim(
                16,
                num_layers=1,
                k_neighbors=8,
                use_pssm_skip=True,
                use_clade_skip=True,
                use_pssm_blosum=True,
                use_js_shrink=True,
            )
            s_model = Struct3dTowerV2(s_cfg)
            e_model = EvoTowerV2(e_cfg)

            s_ckpt = root / "s3d.pt"
            e_ckpt = root / "evo.pt"
            torch.save(
                {
                    "model_arch": STRUCT3D_V2_MODEL_ARCH,
                    "tower_kind": "struct3d",
                    "epoch": 1,
                    "global_step": 5,
                    "model_config": s_cfg.to_dict(),
                    "model_state_dict": s_model.state_dict(),
                    "ema_state_dict": s_model.state_dict(),
                },
                s_ckpt,
            )
            torch.save(
                {
                    "model_arch": EVO_V2_MODEL_ARCH,
                    "tower_kind": "evo",
                    "epoch": 1,
                    "global_step": 5,
                    "model_config": e_cfg.to_dict(),
                    "model_state_dict": e_model.state_dict(),
                    "ema_state_dict": e_model.state_dict(),
                },
                e_ckpt,
            )

            preds_conv = root / "preds_convex.csv"
            preds_c3d = root / "preds_c3d.csv"

            rep_conv = evaluate_disjoint_dev(
                dev_dir=dev_v2_dir,
                checkpoint_path=s_ckpt,
                evo_checkpoint_path=e_ckpt,
                fusion_weight=2.0,
                fusion_mode="per_residue_convex",
                device="cpu",
                out_preds_csv=preds_conv,
            )
            rep_c3d = evaluate_disjoint_dev(
                dev_dir=dev_v2_dir,
                checkpoint_path=s_ckpt,
                evo_checkpoint_path=e_ckpt,
                fusion_weight=2.0,
                fusion_mode="c3d_gated_additive",
                device="cpu",
                out_preds_csv=preds_c3d,
            )

            self.assertEqual(rep_c3d["schema_version"], "VEP_DISJOINT_DEV_EVAL_V2")
            self.assertEqual(rep_c3d["model"]["fusion_mode"], "c3d_gated_additive")

            # Verify PM-07 diagnostics populated & finite
            pm07 = rep_c3d["pm07_diagnostics"]
            self.assertIn("r_h_gnn_vs_skips", pm07)
            self.assertIn("j_rms_share", pm07)
            self.assertIn("h_gnn_rms", pm07)
            self.assertIn("h_skip_rms", pm07)
            self.assertIn("j_rms", pm07)
            self.assertGreater(pm07["num_variants_evaluated"], 0)
            self.assertTrue(0.0 <= pm07["j_rms_share"] <= 1.0)
            self.assertIsNotNone(pm07["r_h_gnn_vs_skips"])

            # Verify v2 axes & PM-08 calibration populated
            dual = rep_c3d["regimes"]["3d_plus_msa"]
            self.assertEqual(dual["clinvar_v2_idr"]["all"]["num_genes"], 2)
            self.assertEqual(dual["clinvar_v2_idr"]["net_new"]["num_genes"], 1)
            self.assertEqual(dual["clinvar_v2_idr"]["multi_domain_idr"]["num_genes"], 1)
            self.assertEqual(dual["mavedb_dms_v2"]["all"]["num_assays"], 1)
            self.assertEqual(dual["mavedb_dms_v2"]["all"]["num_variants"], 5)
            self.assertEqual(dual["pm08_idr_calibration"]["num_idr_genes"], 1)
            self.assertEqual(dual["pm08_idr_calibration"]["strata"]["benign_low_plddt"]["count"], 2)
            self.assertEqual(dual["pm08_idr_calibration"]["strata"]["pathogenic_high_c3d"]["count"], 2)

            # Verify c3d_gated_additive actually alters fused delta_e on the IDR protein relative to per_residue_convex
            with preds_conv.open(encoding="utf-8") as f1, preds_c3d.open(encoding="utf-8") as f2:
                rows_conv = list(csv.DictReader(f1))
                rows_c3d = list(csv.DictReader(f2))
            self.assertEqual(len(rows_conv), len(rows_c3d))
            idr_diffs = [
                abs(float(a["delta_e_3d_plus_msa"]) - float(b["delta_e_3d_plus_msa"]))
                for a, b in zip(rows_conv, rows_c3d)
                if a["accession"] == "V2IDR__1000"
            ]
            self.assertTrue(any(d > 1e-5 for d in idr_diffs), f"Expected fusion diff on IDR protein, got {idr_diffs}")

            # Verify DevV2GateVerdict present and summary printer works cleanly
            self.assertIn("dev_v2_gate", rep_c3d)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _print_summary_table(rep_c3d)
            out_txt = buf.getvalue()
            self.assertIn("Axis 2v2", out_txt)
            self.assertIn("Axis 3", out_txt)
            self.assertIn("PM-07", out_txt)
            self.assertIn("PM-08", out_txt)

            # Verify single-tower EvoTowerV2 also emits PM-07 diagnostics
            rep_evo = evaluate_disjoint_dev(dev_dir=dev_v2_dir, checkpoint_path=e_ckpt, device="cpu")
            self.assertEqual(rep_evo["evaluated_regimes"], ["msa_only"])
            self.assertIn("pm07_diagnostics", rep_evo)
            self.assertAlmostEqual(
                rep_evo["pm07_diagnostics"]["j_rms_share"],
                rep_c3d["pm07_diagnostics"]["j_rms_share"],
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
