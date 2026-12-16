# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for `calibrate_temp_v8.py` (Option-A 48-cell importance-weighted Potts & Indel-HMM calibration)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from vep_train.calibrate_temp_v8 import (
    CalibTargetMode,
    _HmmGridStream,
    _PottsGridStream,
    _hmm_convex_nll_grad_hess_batch_np,
    calibrate_pvvep08_temperature,
    load_option_a_cell_weights,
    make_beta_grid,
    option_a_cell_index,
    option_a_cell_labels,
    option_a_neff_bin_index,
    option_a_seq_len_bin_index,
    solve_beta_from_grid_hermite,
    solve_hmm_temp_from_chunks,
    solve_potts_temp_from_chunks,
)
from vep_train.constants import VepCorpusStratum
from vep_train.dataset import PvvshdCorpus
from vep_train.fold_override import FOLD_OVERRIDE_SCHEMA_VERSION, compute_seq_hash64_sha256
from vep_train.model_v2 import EVO_V6_MODEL_ARCH, STRUCT3D_V4_MODEL_ARCH
from vep_train.pvvep08 import EvoTowerV6, EvoTowerV6Config, Struct3dTowerV4, Struct3dTowerV4Config
from vep_train.tests.test_v40_evotower import _write_synthetic_pvvshd04_corpus


def _write_synthetic_option_a_override(shd_dir: Path, out_json: Path, *, skew_weights: bool = False) -> None:
    manifest_bytes = (shd_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    cells = []
    for c in range(48):
        s_lbl, n_lbl, l_lbl = option_a_cell_labels(c)
        w = (0.5 + 0.05 * c) if skew_weights else 1.0
        cells.append(
            {
                "cell_index": c,
                "stratum": s_lbl,
                "neff_bin": n_lbl,
                "seq_len_bin": l_lbl,
                "corpus_count": 10,
                "isolated_pool_count": 10,
                "train_count": 5,
                "val_count": 5,
                "target_val_count": 5.0,
                "importance_weight": w,
            }
        )

    shards_out = []
    total_rec = 0
    with PvvshdCorpus(shd_dir) as corp:
        for s_idx, sh in enumerate(corp.shards):
            n = len(sh)
            total_rec += n
            seq_h = sh.records["seq_hash64"]
            # Assign half to fold 0 (train) and half to fold 1 (val)
            fids = [0 if (i % 2 == 0) else 1 for i in range(n)]
            shards_out.append(
                {
                    "shard_index": s_idx,
                    "filename": manifest["shards"][s_idx]["filename"],
                    "num_records": n,
                    "seq_hash64_sha256": compute_seq_hash64_sha256(seq_h),
                    "fold_ids": fids,
                }
            )

    payload = {
        "schema_version": FOLD_OVERRIDE_SCHEMA_VERSION,
        "num_folds": 2,
        "allowed_val_folds": [1],
        "total_records": total_rec,
        "num_shards": len(shards_out),
        "source_manifest_sha256": manifest_sha,
        "option_a_summary": {"cells": cells},
        "shards": shards_out,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class TestCalibrateTempV8(unittest.TestCase):
    def test_option_a_48_cell_edges_match_rust_folds_rs(self) -> None:
        # NeffBin edges: <10 (incl NaN/-inf), 10..64, 64..256, >=256
        self.assertEqual(option_a_neff_bin_index(float("nan")), 0)
        self.assertEqual(option_a_neff_bin_index(-5.0), 0)
        self.assertEqual(option_a_neff_bin_index(9.999), 0)
        self.assertEqual(option_a_neff_bin_index(10.0), 1)
        self.assertEqual(option_a_neff_bin_index(63.999), 1)
        self.assertEqual(option_a_neff_bin_index(64.0), 2)
        self.assertEqual(option_a_neff_bin_index(255.999), 2)
        self.assertEqual(option_a_neff_bin_index(256.0), 3)

        # SeqLenBin edges: <150, 150..300, 300..600, >=600
        self.assertEqual(option_a_seq_len_bin_index(149), 0)
        self.assertEqual(option_a_seq_len_bin_index(150), 1)
        self.assertEqual(option_a_seq_len_bin_index(299), 1)
        self.assertEqual(option_a_seq_len_bin_index(300), 2)
        self.assertEqual(option_a_seq_len_bin_index(599), 2)
        self.assertEqual(option_a_seq_len_bin_index(600), 3)

        # Full 48-cell grid ordering
        self.assertEqual(option_a_cell_index(int(VepCorpusStratum.PDB100), 5.0, 100), 0)
        self.assertEqual(option_a_cell_labels(0), ("pdb100", "<10", "<150"))
        self.assertEqual(option_a_cell_index(int(VepCorpusStratum.MSA_ONLY), 512.0, 700), 47)
        self.assertEqual(option_a_cell_labels(47), ("msa_only", ">=256", ">=600"))
        with self.assertRaises(ValueError):
            option_a_cell_index(0, 10.0, 200)

    def test_potts_and_hmm_convex_recovery_and_streaming_parity(self) -> None:
        rng = np.random.default_rng(2026)
        n_sites = 4000
        t_true = 1.75
        logits = rng.normal(0.0, 2.0, size=(n_sites, 20)).astype(np.float32)
        scaled = logits.astype(np.float64) / t_true
        scaled -= scaled.max(axis=-1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=-1, keepdims=True)
        cdf = np.cumsum(probs, axis=-1)
        u = rng.random(size=(n_sites, 1))
        targets = np.clip((u > cdf).sum(axis=-1), 0, 19).astype(np.int64)

        w_unw = np.ones((n_sites,), dtype=np.float64)
        # Skew weights to confirm weighted != unweighted when cell temperatures differ
        w_imp = np.where(np.arange(n_sites) < n_sites // 2, 3.0, 0.25)

        res_ram = solve_potts_temp_from_chunks([(logits, targets, w_imp, w_unw)])
        self.assertLess(abs(res_ram["unweighted_t_star"] - t_true), 0.08)
        self.assertLess(res_ram["weighted_nll_tstar"], res_ram["weighted_nll_t1"])

        # Verify O(1) Pass-1 Hermite streaming matches exact in-RAM Newton to < 1e-4 AND exact T=1.0 NLL
        # even on an asymmetric [min_temp, max_temp] bracket where 1.0 is NOT a grid point!
        grid = make_beta_grid(min_temp=0.2, max_temp=7.0, num_points=25)
        stream = _PottsGridStream.create(grid)
        stream.update(logits[:2000], targets[:2000], w_imp[:2000], w_unw[:2000])
        stream.update(logits[2000:], targets[2000:], w_imp[2000:], w_unw[2000:])
        bw_h, _ = solve_beta_from_grid_hermite(grid, stream.w_g / stream.w_mass, stream.w_h / stream.w_mass)
        self.assertLess(abs((1.0 / bw_h) - res_ram["weighted_t_star"]), 1e-4)
        self.assertAlmostEqual(stream.w_nll_t1_sum / stream.w_mass, res_ram["weighted_nll_t1"], places=10)
        self.assertAlmostEqual(stream.u_nll_t1_sum / stream.u_mass, res_ram["unweighted_nll_t1"], places=10)

        # Verify canonical PVVSHD bitmask (1=MD, 2=DD, 4=MI, 8=II) & finiteness guard
        hmm_z = np.array(
            [
                [0.0, 5.0, 10.0, -4.0],  # v=1 (only_md) -> 0 obs
                [0.5, -1.0, 2.0, 1.0],   # v=4 (only_mi) -> 0 obs
                [1.0, 2.0, -0.5, 0.2],   # v=3 (MD|DD) -> ok_dd ONLY (1 obs, NOT ok_both_m!)
                [-1.0, 0.3, 1.5, -0.4],  # v=5 (MD|MI) -> ok_both_m ONLY (1 obs, NOT ok_dd!)
                [-3.0, 2.0, 1.5, 3.0],   # v=15 (all) -> 3 obs
                [0.2, 0.3, 0.4, 0.5],    # v=15 with NaN target -> 0 obs on NaN cols
            ],
            dtype=np.float32,
        )
        hmm_q = np.array(
            [
                [0.1, 0.2, 0.1, 0.8],
                [0.1, 0.2, 0.1, 0.8],
                [0.2, 0.6, 0.0, 0.1],
                [0.3, 0.0, 0.2, 0.1],
                [0.3, 0.6, 0.2, 0.1],
                [np.nan, np.nan, np.nan, np.nan],
            ],
            dtype=np.float32,
        )
        # Single-row checks for v=1, v=4, v=3, v=5, v=15, NaN
        for row_idx, mask_val, expected_obs in [(0, 1, 0), (1, 4, 0), (2, 3, 1), (3, 5, 1), (4, 15, 3), (5, 15, 0)]:
            nll_r, g_r, h_r, _, n_o = _hmm_convex_nll_grad_hess_batch_np(
                hmm_z[row_idx : row_idx + 1],
                hmm_q[row_idx : row_idx + 1],
                np.array([mask_val], dtype=np.int64),
                np.ones(1),
                0.5,
            )
            self.assertEqual(n_o, expected_obs, msg=f"mask={mask_val} expected {expected_obs} obs, got {n_o}")
            self.assertTrue(np.isfinite(nll_r) and np.isfinite(g_r) and np.isfinite(h_r))
            self.assertGreaterEqual(h_r, 0.0)
        # Verify v=3 (MD|DD) depends ONLY on col 1 (DD), not col 0/2 (MD/MI)
        nll_3a, _, _, _, _ = _hmm_convex_nll_grad_hess_batch_np(
            np.array([[1.0, 2.0, -0.5, 0.2]], dtype=np.float32),
            np.array([[0.2, 0.6, 0.0, 0.1]], dtype=np.float32),
            np.array([3], dtype=np.int64),
            np.ones(1),
            0.7,
        )
        nll_3b, _, _, _, _ = _hmm_convex_nll_grad_hess_batch_np(
            np.array([[9.0, 2.0, -9.0, 0.2]], dtype=np.float32),
            np.array([[0.9, 0.6, 0.9, 0.1]], dtype=np.float32),
            np.array([3], dtype=np.int64),
            np.ones(1),
            0.7,
        )
        self.assertAlmostEqual(nll_3a, nll_3b, places=12)
        # Verify v=5 (MD|MI) depends ONLY on cols 0 & 2, not col 1 (DD)
        nll_5a, _, _, _, _ = _hmm_convex_nll_grad_hess_batch_np(
            np.array([[-1.0, 0.3, 1.5, -0.4]], dtype=np.float32),
            np.array([[0.3, 0.0, 0.2, 0.1]], dtype=np.float32),
            np.array([5], dtype=np.int64),
            np.ones(1),
            0.7,
        )
        nll_5b, _, _, _, _ = _hmm_convex_nll_grad_hess_batch_np(
            np.array([[-1.0, 8.0, 1.5, -0.4]], dtype=np.float32),
            np.array([[0.3, 0.9, 0.2, 0.1]], dtype=np.float32),
            np.array([5], dtype=np.int64),
            np.ones(1),
            0.7,
        )
        self.assertAlmostEqual(nll_5a, nll_5b, places=12)

        # Synthetic Indel-HMM temperature recovery (T_hmm_true = 1.35)
        t_hmm_true = 1.35
        n_h = 2000
        hz = rng.normal(0.0, 1.8, size=(n_h, 4)).astype(np.float32)
        # Soft targets from exact 3-way M-state simplex & DD/II sigmoids at t_hmm_true
        b_h = 1.0 / t_hmm_true
        m_logits = np.stack([np.zeros(n_h), hz[:, 0] * b_h, hz[:, 2] * b_h], axis=-1)
        m_logits -= m_logits.max(axis=-1, keepdims=True)
        m_p = np.exp(m_logits)
        m_p /= m_p.sum(axis=-1, keepdims=True)
        hq = np.zeros((n_h, 4), dtype=np.float32)
        hq[:, 0] = m_p[:, 1]
        hq[:, 2] = m_p[:, 2]
        hq[:, 1] = 1.0 / (1.0 + np.exp(-hz[:, 1] * b_h))
        hq[:, 3] = 1.0 / (1.0 + np.exp(-hz[:, 3] * b_h))
        hv = np.full((n_h,), 0x0F, dtype=np.int64)
        t_hmm_hat, obs_cnt = solve_hmm_temp_from_chunks([(hz, hq, hv, np.ones(n_h))])
        self.assertIsNotNone(t_hmm_hat)
        assert t_hmm_hat is not None
        self.assertEqual(obs_cnt, 3 * n_h)
        self.assertLess(abs(t_hmm_hat - t_hmm_true), 1e-4)

    def test_end_to_end_calibration_fail_closed_and_streaming_mode(self) -> None:
        torch.manual_seed(17)
        s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4)
        evo_cfg = EvoTowerV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4)
        s3d_m = Struct3dTowerV4(s3d_cfg).eval()
        evo_m = EvoTowerV6(evo_cfg).eval()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd_dir = root / "shards"
            _write_synthetic_pvvshd04_corpus(shd_dir)
            fo_path = root / "fold_override_v3.json"
            _write_synthetic_option_a_override(shd_dir, fo_path, skew_weights=True)

            w48, _ = load_option_a_cell_weights(fo_path)
            self.assertEqual(w48.shape, (48,))

            s3d_ckpt = root / "s3d_v4.pt"
            evo_ckpt = root / "evo_v6.pt"
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()}, s3d_ckpt)
            torch.save({"model_arch": EVO_V6_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": evo_m.state_dict()}, evo_ckpt)

            # Fail-closed: val_fold=0 forbidden by allowed_val_folds=[1]
            with self.assertRaisesRegex(ValueError, "forbidden"):
                calibrate_pvvep08_temperature(
                    checkpoint_path=s3d_ckpt, shards_dir=shd_dir, fold_override_path=fo_path, val_fold=0, device_str="cpu", amp_mode="none",
                )
            # Fail-closed: EvoTowerV6 rejects --target wt
            with self.assertRaisesRegex(ValueError, "INV-V2-ANTI-COPY-3"):
                calibrate_pvvep08_temperature(
                    checkpoint_path=evo_ckpt, shards_dir=shd_dir, fold_override_path=fo_path, val_fold=1,
                    target_mode=CalibTargetMode.WT, device_str="cpu", amp_mode="none",
                )

            # Compare in-RAM Newton vs forced O(1) multi-pass streaming on Struct3dTowerV4
            r_ram = calibrate_pvvep08_temperature(
                checkpoint_path=s3d_ckpt, shards_dir=shd_dir, fold_override_path=fo_path, val_fold=1,
                device_str="cpu", amp_mode="none", in_ram_max_sites=10_000_000,
            )
            r_stream = calibrate_pvvep08_temperature(
                checkpoint_path=s3d_ckpt, shards_dir=shd_dir, fold_override_path=fo_path, val_fold=1,
                device_str="cpu", amp_mode="none", in_ram_max_sites=1,
            )
            self.assertEqual(r_ram["solver_mode"], "in_ram_newton")
            self.assertTrue(r_stream["solver_mode"].startswith("streaming_o1_pass"))
            self.assertLess(abs(r_ram["weighted_t_star"] - r_stream["weighted_t_star"]), 1e-4)
            self.assertLess(abs(r_ram["unweighted_t_star"] - r_stream["unweighted_t_star"]), 1e-4)
            self.assertIsNotNone(r_ram["wt_diagnostic"])
            self.assertGreater(r_ram["t_hmm_num_obs"], 0)

            # EvoTowerV6 with and without --drop-hopfield
            r_evo = calibrate_pvvep08_temperature(
                checkpoint_path=evo_ckpt, shards_dir=shd_dir, fold_override_path=fo_path, val_fold=1,
                drop_hopfield=False, device_str="cpu", amp_mode="none",
            )
            r_evo_dh = calibrate_pvvep08_temperature(
                checkpoint_path=evo_ckpt, shards_dir=shd_dir, fold_override_path=fo_path, val_fold=1,
                drop_hopfield=True, device_str="cpu", amp_mode="none",
            )
            self.assertFalse(r_evo["drop_hopfield"])
            self.assertTrue(r_evo_dh["drop_hopfield"])
            self.assertGreater(r_evo_dh["weighted_t_star"], 0.0)


if __name__ == "__main__":
    unittest.main()
