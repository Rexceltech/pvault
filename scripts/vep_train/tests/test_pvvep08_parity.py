# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & bit-parity tests for `PVVEP08` (`Struct3dTowerV4`, `EvoTowerV6`, 6-site `sqrt(w_i w_j)` Convex LoP)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from vep_train.constants import (
    BLOSUM62_PCA4_U_F64,
    EVO_V8_OFF_GAUSS_DCA_SUMMARY,
    NUM_AA_CHANNELS,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    PVVEP08_EVO_NODE_IN_DIM,
    PVVEP08_HEADER_BYTES,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN,
    S3D_V4_PHYS_SKIP_INIT_TUPLE,
    Pvvep08FusionMode,
)
from vep_train.export_pvvep import _build_synthetic_pvvep02_struct3d_sample
from vep_train.features import (
    compute_blosum62_pca4_bilinear_batch_numpy,
    compute_blosum62_pca4_bilinear_single_numpy,
)
from vep_train.indel_math import (
    compute_pvvep08_tower_cond_w_numpy,
    eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy,
    indel_transition_simplex_numpy,
    score_pvvep08_fused_indel_edit_unified_mdi_nats_numpy,
)
from vep_train.model_v2 import (
    EVO_V6_MODEL_ARCH,
    STRUCT3D_V4_MODEL_ARCH,
    collate_struct3d_v2_batch,
)
from vep_train.pvvep08 import (
    EvoTowerV6,
    EvoTowerV6Config,
    MmapPvvep08Model,
    Struct3dTowerV4,
    Struct3dTowerV4Config,
    build_synthetic_evo_v6_sample,
    collate_evo_v6_batch,
    collate_evo_v6_packed,
    compute_n_eff_div_numpy,
    export_pvvep08_binary,
    numpy_infer_pvvep08_evo,
    numpy_infer_pvvep08_struct3d,
    numpy_pvvep08_fuse_towers,
)
from vep_train.train import build_optimizer


def _brute_force_ew_f64(
    h_i: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    site_weights: np.ndarray,
    seq: np.ndarray,
    alive: np.ndarray,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    seq_len = int(len(seq))
    w = np.where(np.isfinite(site_weights) & (site_weights > 0.0), site_weights.astype(np.float64), 0.0)
    sw = np.sqrt(w)
    e = 0.0
    for i in range(seq_len):
        if not alive[i] or w[i] == 0.0:
            continue
        ai = int(seq[i])
        e += w[i] * float(h_i[i, ai])
        for s in range(nbr_idx.shape[1]):
            if not edge_mask[i, s]:
                continue
            j = int(nbr_idx[i, s])
            if j > i and alive[j] and sw[j] > 0.0:
                aj = int(seq[j])
                e += (sw[i] * sw[j]) * float(j_ij[i, s, ai, aj])
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = hopfield_w.astype(np.float64)
        g64 = hopfield_gamma_eff.astype(np.float64)
        s_vec = np.zeros_like(g64)
        q_vec = np.zeros_like(g64)
        for i in range(seq_len):
            if not alive[i] or w[i] == 0.0:
                continue
            v = w64[i, int(seq[i])]
            s_vec += sw[i] * v
            q_vec += w[i] * (v * v)
        e += 0.5 * float(np.sum(g64 * (s_vec * s_vec - q_vec)))
    return float(e)


class TestPvvep08Parity(unittest.TestCase):
    def test_struct3d_v4_phys_skip_gauge_anchor_and_zero_ins_aa_skip(self) -> None:
        torch.manual_seed(17)
        cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=16, partner_k_neighbors=4)
        model = Struct3dTowerV4(cfg)
        model.eval()
        smp = _build_synthetic_pvvep02_struct3d_sample(cfg.to_dict())
        batch = collate_struct3d_v2_batch([smp])

        # Verify L2 anchor is 0.0 at init and strictly positive when moved
        self.assertAlmostEqual(float(model.compute_phys_skip_l2_anchor_loss().item()), 0.0, places=7)
        lam_init = model.effective_phys_skip_weights().detach().numpy()
        for got, exp in zip(lam_init, S3D_V4_PHYS_SKIP_INIT_TUPLE):
            self.assertAlmostEqual(float(got), float(exp), places=5)

        # Verify 1D phys_skip_weight_raw is excluded from AdamW weight decay
        opt = build_optimizer(model, lr=1e-3, weight_decay=1e-2)
        nodec_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
        self.assertIn(id(model.phys_skip_weight_raw), nodec_ids)

        with torch.no_grad():
            out_a = model(batch, return_aux=False)
            model.phys_skip_weight_raw.add_(1.5)
            out_b = model(batch, return_aux=False)

        self.assertGreater(float(model.compute_phys_skip_l2_anchor_loss().item()), 0.01)
        # Zero-sum gauge on h_i and double-centered symmetry on J_ij
        l_q = int(smp.query_len)
        h_b = out_b.h_i[0, :l_q].numpy()
        self.assertLess(float(np.max(np.abs(h_b.sum(axis=-1)))), 1e-4)
        j_b = out_b.J_ij[0, :l_q].numpy()
        self.assertLess(float(np.max(np.abs(j_b.sum(axis=-1)))), 1e-4)
        self.assertLess(float(np.max(np.abs(j_b.sum(axis=-2)))), 1e-4)
        # Active MJ/DSSP/Gly skips change h_i and J_ij
        self.assertGreater(float((out_b.h_i - out_a.h_i).abs().max().item()), 1e-2)
        self.assertGreater(float((out_b.J_ij - out_a.J_ij).abs().max().item()), 1e-2)
        # Strictly ZERO physical skip on head_ins_aa
        self.assertEqual(float((out_b.ins_aa_logits - out_a.ins_aa_logits).abs().max().item()), 0.0)

    def test_blosum62_pca4_orthonormality_and_transpose_equivariance(self) -> None:
        gram = BLOSUM62_PCA4_U_F64.T @ BLOSUM62_PCA4_U_F64
        self.assertLess(float(np.max(np.abs(gram - np.eye(4)))), 1e-13)
        rng = np.random.default_rng(99)
        j_uv = rng.normal(size=(NUM_AA_CHANNELS, NUM_AA_CHANNELS))
        j_uv -= j_uv.mean(axis=0, keepdims=True)
        j_uv -= j_uv.mean(axis=1, keepdims=True)
        b_uv = compute_blosum62_pca4_bilinear_single_numpy(j_uv)
        b_vu = compute_blosum62_pca4_bilinear_single_numpy(j_uv.T)
        self.assertLess(float(np.max(np.abs(b_vu - b_uv.reshape(4, 4).T.reshape(16)))), 1e-6)
        b_batch = compute_blosum62_pca4_bilinear_batch_numpy(np.stack([j_uv, j_uv.T], axis=0))
        self.assertLess(float(np.max(np.abs(b_batch[0].reshape(16) - b_uv))), 1e-6)
        self.assertLess(float(np.max(np.abs(b_batch[1].reshape(16) - b_vu))), 1e-6)

    def test_evo_v6_padded_vs_packed_and_export_parity_both_pca4_modes(self) -> None:
        for use_pca4 in (False, True):
            with self.subTest(use_blosum_pca4_edge=use_pca4):
                torch.manual_seed(31 + int(use_pca4))
                s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(
                    hidden_dim=32, num_layers=2, k_neighbors=16, partner_k_neighbors=4
                )
                evo_cfg = EvoTowerV6Config.for_hidden_dim(
                    hidden_dim=48,
                    num_layers=2,
                    k_neighbors=16,
                    j_low_rank=8,
                    hopfield_rank=4,
                    use_gauss_dca_skip=True,
                    use_blosum_pca4_edge=use_pca4,
                )
                self.assertEqual(evo_cfg.node_in_dim, PVVEP08_EVO_NODE_IN_DIM)
                self.assertEqual(evo_cfg.boltz_gate_out_dim, 2)
                self.assertEqual(evo_cfg.gdca_summary_off, EVO_V8_OFF_GAUSS_DCA_SUMMARY)
                self.assertEqual(evo_cfg.edge_in_dim, 91 if use_pca4 else 75)

                s3d_m = Struct3dTowerV4(s3d_cfg).eval()
                evo_m = EvoTowerV6(evo_cfg).eval()

                # Verify padded vs packed forward parity on EvoTowerV6
                smp_a = build_synthetic_evo_v6_sample(evo_cfg.to_dict(), seed=201)
                smp_b = build_synthetic_evo_v6_sample(evo_cfg.to_dict(), seed=202)
                batch_pad = collate_evo_v6_batch([smp_a, smp_b])
                batch_pck = collate_evo_v6_packed([smp_a, smp_b], pad_multiple=16)
                with torch.no_grad():
                    out_pad = evo_m(batch_pad, return_aux=False, materialize_dense_j=True)
                    out_pck = evo_m.forward_packed(batch_pck, return_aux=False, materialize_dense_j=True)
                l_a = smp_a.seq_len
                self.assertLess(
                    float(torch.max(torch.abs(out_pad.h_i[0, :l_a] - out_pck.h_i[:l_a])).item()), 1e-5
                )
                self.assertLess(
                    float(torch.max(torch.abs(out_pad.J_ij[0, :l_a] - out_pck.J_ij[:l_a])).item()), 1e-5
                )

                # Full export_pvvep08_binary + MmapPvvep08Model + PyTorch <-> NumPy parity (< 1e-5)
                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    s3d_ckpt = td_p / "s3d_v4.pt"
                    evo_ckpt = td_p / "evo_v6.pt"
                    out_bin = td_p / "model_v8.pvvep"
                    torch.save(
                        {
                            "model_arch": STRUCT3D_V4_MODEL_ARCH,
                            "model_config": s3d_cfg.to_dict(),
                            "model_state_dict": s3d_m.state_dict(),
                        },
                        s3d_ckpt,
                    )
                    torch.save(
                        {
                            "model_arch": EVO_V6_MODEL_ARCH,
                            "model_config": evo_cfg.to_dict(),
                            "model_state_dict": evo_m.state_dict(),
                        },
                        evo_ckpt,
                    )
                    meta = export_pvvep08_binary(
                        struct3d_checkpoints=[s3d_ckpt],
                        evo_checkpoints=[evo_ckpt],
                        out_path=out_bin,
                        fusion_mode=Pvvep08FusionMode.ADDITIVE_BAYESIAN_POE_V82,
                        s3d_potts_temp=1.314,
                        evo_potts_temp=2.255,
                        parity_tol=1.0e-5,
                    )
                    self.assertEqual(meta["format"], "PVVEP08")
                    self.assertEqual(meta["evo_use_blosum_pca4_edge"], use_pca4)
                    self.assertLess(meta["parity"]["struct3d_v4"]["max_abs_h_diff"], 1e-5)
                    self.assertLess(meta["parity"]["struct3d_v4"]["max_abs_j_diff"], 1e-5)
                    self.assertLess(meta["parity"]["evo_v6"]["max_abs_h_diff"], 1e-5)
                    self.assertLess(meta["parity"]["evo_v6"]["max_abs_j_diff"], 1e-5)
                    self.assertLess(meta["parity"]["evo_v6"]["max_abs_hopfield_w_diff"], 1e-5)
                    with MmapPvvep08Model(out_bin) as mm:
                        self.assertEqual(mm.header.payload_offset, PVVEP08_HEADER_BYTES)
                        self.assertEqual(mm.header.evo_blosum_pca4_enabled, use_pca4)

    def test_exact_6site_sqrtw_hamiltonian_python_vs_brute_force_lt_1e12(self) -> None:
        rng = np.random.default_rng(777)
        seq_len = 14
        k = 6
        wt = rng.integers(0, NUM_AA_CHANNELS, size=(seq_len,), dtype=np.int64)

        # Build exact dyadic zero-sum reciprocal towers (s3d + evo with Hopfield)
        nbr = np.zeros((seq_len, k), dtype=np.int64)
        em = np.zeros((seq_len, k), dtype=np.bool_)
        for i in range(seq_len):
            cands = [j for j in range(max(0, i - 3), min(seq_len, i + 4)) if j != i][:k]
            for s, j in enumerate(cands):
                nbr[i, s] = j
                em[i, s] = True

        def _make_tower(with_hop: bool) -> dict[str, np.ndarray]:
            h_i = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
            for i in range(seq_len):
                v = rng.integers(-4, 5, size=(10,)).astype(np.float64) * 0.125
                h_i[i, :10] = v
                h_i[i, 10:] = -v
            j_ij = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float64)
            for i in range(seq_len):
                for s in range(k):
                    if not em[i, s]:
                        continue
                    j = int(nbr[i, s])
                    if i < j:
                        rev = [t for t in range(k) if em[j, t] and int(nbr[j, t]) == i][0]
                        blk = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float64)
                        q = rng.integers(-3, 4, size=(10, 10)).astype(np.float64) * 0.0625
                        blk[:10, :10] = q
                        blk[:10, 10:] = -q
                        blk[10:, :10] = -q
                        blk[10:, 10:] = q
                        j_ij[i, s] = blk
                        j_ij[j, rev] = blk.T
            out: dict[str, np.ndarray] = {
                "h_i": h_i.astype(np.float32),
                "j_ij": j_ij.astype(np.float32),
                "nbr_idx": nbr,
                "edge_mask": em,
                "indel_hmm_logits": np.zeros((seq_len, 4), dtype=np.float32),
                "ins_aa_logits": np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32),
            }
            if with_hop:
                r = 4
                hw = np.zeros((seq_len, NUM_AA_CHANNELS, r), dtype=np.float64)
                for i in range(seq_len):
                    q = rng.integers(-3, 4, size=(10, r)).astype(np.float64) * 0.125
                    hw[i, :10, :] = q
                    hw[i, 10:, :] = -q
                out["hopfield_w"] = hw.astype(np.float32)
                out["hopfield_gamma_eff"] = np.array([0.25, 0.125, 0.5, 0.0625], dtype=np.float32)
            return out

        s3d_out = _make_tower(False)
        evo_out = _make_tower(True)
        plddt = np.linspace(30.0, 90.0, seq_len, dtype=np.float32)  # c_3d[0] == 0 boundary
        coord_valid = np.ones((seq_len,), dtype=np.bool_)
        has_col = np.ones((seq_len,), dtype=np.bool_)
        has_col[-1] = False  # m_evo[-1] == 0 boundary
        ts = np.zeros((seq_len, 4), dtype=np.float32)
        ts[:, 1] = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)

        fused = numpy_pvvep08_fuse_towers(
            s3d_out=s3d_out,
            evo_out=evo_out,
            wt_aa=wt,
            has_msa_col=has_col,
            tier_neff=64.0,
            shell_log1p_neff=[1.5, 2.0, 2.5, 3.0, 3.5],
            fusion_mode=int(Pvvep08FusionMode.ADDITIVE_BAYESIAN_POE_V82),
            s3d_potts_temp=1.314,
            evo_potts_temp=2.255,
            coord_valid=coord_valid,
            structure_modality=2,
            plddt=plddt,
            tier_scalars=ts,
        )
        a3 = fused["alpha_3d"]
        be = fused["beta_evo"]
        self.assertTrue(bool(np.all(a3 + be <= 1.0 + 1e-6)))
        t3 = fused["s3d_potts_temp"]
        te = fused["evo_potts_temp"]
        alive_all = np.ones((seq_len,), dtype=np.bool_)

        def _bf(seq: np.ndarray, alive: np.ndarray) -> float:
            return (
                _brute_force_ew_f64(s3d_out["h_i"], s3d_out["j_ij"], nbr, em, a3, seq, alive) / t3
                + _brute_force_ew_f64(
                    evo_out["h_i"], evo_out["j_ij"], nbr, em, be, seq, alive,
                    evo_out["hopfield_w"], evo_out["hopfield_gamma_eff"],
                ) / te
            )

        e_wt = _bf(wt, alive_all)
        # Multi-mutant including both w_i == 0 endpoints
        muts = [(0, int((wt[0] + 1) % 20)), (3, int((wt[3] + 4) % 20)), (6, int((wt[6] + 7) % 20)), (seq_len - 1, int((wt[-1] + 2) % 20))]
        seq_m = wt.copy()
        for p, a in muts:
            seq_m[p] = a
        exp_mm = _bf(seq_m, alive_all) - e_wt
        got_mm = (
            sum(float(fused["fused_single_de_nats"][p, a]) for p, a in muts)
            + eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy(s3d_out["j_ij"], nbr, em, a3, wt, muts) / t3
            + eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy(
                evo_out["j_ij"], nbr, em, be, wt, muts,
                hopfield_w=evo_out["hopfield_w"], hopfield_gamma_eff=evo_out["hopfield_gamma_eff"],
            ) / te
        )
        self.assertLess(abs(got_mm - exp_mm), 1e-12)

        # Pure deletion [4..8) & delins (4, 8) -> [alt] (p=4: del [4..7), sub (7, alt))
        sx = indel_transition_simplex_numpy([0.0, 0.0, 0.0, 0.0])
        def _hmm_del(ds: int, de: int) -> float:
            acc = 0.0
            for i in range(ds, de):
                w_i = float(a3[i]) + float(be[i])
                acc += w_i * ((sx[1] - sx[0]) if i == ds else (sx[3] - sx[0]))
            if de < seq_len:
                acc += (float(a3[de]) + float(be[de])) * (sx[4] - sx[0])
            return acc

        alive_del = alive_all.copy()
        alive_del[4:8] = False
        exp_del = (_bf(wt, alive_del) - e_wt) + _hmm_del(4, 8)
        got_del = score_pvvep08_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt, del_start=4, del_end=8, ins_aa=np.zeros((0,), dtype=np.int64),
            fused=fused, s3d_out=s3d_out, evo_out=evo_out, indel_reg_half_win=0,
        )
        self.assertLess(abs(got_del - exp_del), 1e-12)

        alt = next(a for a in range(NUM_AA_CHANNELS) if a not in set(wt[4:8].tolist()))
        seq_di = wt.copy()
        seq_di[7] = alt
        alive_di = alive_all.copy()
        alive_di[4:7] = False
        exp_di = (_bf(seq_di, alive_di) - e_wt) + _hmm_del(4, 7)
        got_di = score_pvvep08_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt, del_start=4, del_end=8, ins_aa=np.array([alt], dtype=np.int64),
            fused=fused, s3d_out=s3d_out, evo_out=evo_out, indel_reg_half_win=0,
        )
        self.assertLess(abs(got_di - exp_di), 1e-12)

    def test_n_eff_div_nan_clamping_and_zero_torch_isolation(self) -> None:
        n_mixed = compute_n_eff_div_numpy([float("inf"), float("nan"), -5.0, 0.0, 100.0])
        self.assertTrue(math.isfinite(n_mixed) and n_mixed > 0.0)
        self.assertAlmostEqual(compute_n_eff_div_numpy([float("inf"), 0.0, 0.0, 0.0, 0.0]), 0.05 * math.expm1(12.0), places=6)
        self.assertEqual(compute_n_eff_div_numpy([float("nan"), float("-inf"), -5.0, 0.0, 0.0]), 0.0)
        self.assertEqual(compute_n_eff_div_numpy([0.0] * 5), 0.0)
        # Verify vep_train.pvvep08_numpy -> vep_train_v8.physics.fusion preserves INV-V8-ZERO-TORCH-1
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, vep_train.pvvep08_numpy; assert 'torch' not in sys.modules"],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_shell0_dropout_and_clean_218d_feature_builder(self) -> None:
        from vep_train.constants import EVO_V8_NODE_IN_DIM, EVO_V8_OFF_GAUSS_DCA_SUMMARY
        from vep_train.dataset import PvvshdCorpus
        from vep_train.features import ModalityDropoutConfig
        from vep_train.pvvep08 import build_evo_v6_sample_numpy
        from vep_train.tests.test_v40_evotower import _write_synthetic_pvvshd04_corpus

        with tempfile.TemporaryDirectory() as td:
            shd_dir = Path(td) / "shards"
            _write_synthetic_pvvshd04_corpus(shd_dir)
            evo_cfg = EvoTowerV6Config.for_hidden_dim(
                hidden_dim=32,
                num_layers=2,
                k_neighbors=8,
                j_low_rank=4,
                hopfield_rank=4,
                use_blosum_pca4_edge=True,
            )
            drop_off = ModalityDropoutConfig(
                msa_col_mask_prob=0.0,
                shallow_shell_drop_prob=0.0,
            )
            with PvvshdCorpus(shd_dir) as corpus:
                sample = corpus[0]
                # Eval mode must NEVER apply Shell-0 dropout even if prob=1.0
                rec_eval = build_evo_v6_sample_numpy(
                    sample,
                    is_training=False,
                    model_cfg=evo_cfg,
                    dropout_cfg=drop_off,
                    rng=np.random.default_rng(7),
                    shell0_dropout_prob=1.0,
                )
                self.assertEqual(rec_eval.node_feat.shape[-1], EVO_V8_NODE_IN_DIM)
                self.assertIsNotNone(rec_eval.blosum_pca4_edge)
                self.assertGreater(float(np.abs(rec_eval.node_feat[:, 20:100]).max()), 0.0)

                # Train mode with shell0_dropout_prob=1.0 drops shells 1..4 & deep/clade/coev tracks
                # while keeping Shell-0 (0..20, 100) and preserving full deep targets.
                rec_drop = build_evo_v6_sample_numpy(
                    sample,
                    is_training=True,
                    model_cfg=evo_cfg,
                    dropout_cfg=drop_off,
                    rng=np.random.default_rng(7),
                    masked_view_prob=0.0,
                    shell0_dropout_prob=1.0,
                )
                self.assertEqual(rec_drop.node_feat.shape[-1], EVO_V8_NODE_IN_DIM)
                self.assertGreater(float(np.abs(rec_drop.node_feat[:, 0:20]).max()), 0.0)
                self.assertEqual(float(np.abs(rec_drop.node_feat[:, 20:100]).max()), 0.0)
                self.assertGreater(float(np.abs(rec_drop.node_feat[:, 100]).max()), 0.0)
                self.assertEqual(float(np.abs(rec_drop.node_feat[:, 101:105]).max()), 0.0)
                # Clade (120..160), Boltz (160..209), GaussDCA summary (209..212) must all be zeroed
                self.assertEqual(float(np.abs(rec_drop.node_feat[:, 120:EVO_V8_OFF_GAUSS_DCA_SUMMARY + 3]).max()), 0.0)
                # Deep targets must remain uncorrupted
                np.testing.assert_allclose(rec_drop.deep_aa_target, rec_eval.deep_aa_target, atol=1e-6)

    def test_mmap_pvvep08_corrupt_phys_skip_padding_raises_value_error_not_buffer_error(self) -> None:
        import hashlib
        import struct
        from vep_train.dataset import crc32c
        from vep_train.export_pvvep import _tensor_specs_for_pvvep02_struct3d, compute_member_layout
        from vep_train.model_v2 import STRUCT3D_V4_MODEL_ARCH
        from vep_train.pvvep08 import MmapPvvep08Model, export_pvvep08_binary

        torch.manual_seed(33)
        s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=16, partner_k_neighbors=4)
        s3d_m = Struct3dTowerV4(s3d_cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "s3d.pt"
            bin_p = Path(td) / "v8.pvvep"
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()}, ckpt)
            export_pvvep08_binary(struct3d_checkpoints=[ckpt], evo_checkpoints=[], out_path=bin_p, auto_synthetic_verify=False)

            raw = bytearray(bin_p.read_bytes())
            with MmapPvvep08Model(bin_p) as mm:
                hdr = mm.header
            specs = _tensor_specs_for_pvvep02_struct3d(
                hidden_dim=hdr.s3d_hidden_dim, msg_dim=hdr.s3d_msg_dim, ffn_dim=hdr.s3d_ffn_dim,
                j_head_hidden=hdr.s3d_j_head_hidden, global_ctx_bottleneck=hdr.s3d_global_ctx_bottleneck,
                num_layers=hdr.s3d_num_layers, node_in_dim=hdr.s3d_node_in_dim, edge_in_dim=hdr.s3d_edge_in_dim,
                include_indel_hb_weights=True, include_phys_skip_weights=True,
            )
            layout, _ = compute_member_layout(specs)
            off_map = {sp.name: off for sp, off in zip(specs, layout)}
            # Corrupt reserved padding float #5 (bytes 20..24) of s3d_phys_skip_weights & refresh checksums
            pad_off = hdr.s3d_payload_offset + off_map["s3d_phys_skip_weights"] + 5 * 4
            struct.pack_into("<f", raw, pad_off, 1.0)
            payload = bytes(raw[hdr.payload_offset : hdr.payload_offset + hdr.payload_bytes])
            struct.pack_into("<I", raw, 64, crc32c(payload))
            raw[72:104] = hashlib.sha256(payload).digest()
            hdr_crc = crc32c(bytes(raw[:68]) + bytes(raw[72:512]))
            struct.pack_into("<I", raw, 68, hdr_crc)
            bad_p = Path(td) / "v8_bad_pad.pvvep"
            bad_p.write_bytes(bytes(raw))

            with self.assertRaisesRegex(ValueError, "non-zero s3d_phys_skip_weights padding"):
                MmapPvvep08Model(bad_p)

    def test_score_evo_v4_samples_with_rms_preserves_evo_v6_blosum_pca4_edge(self) -> None:
        from dataclasses import replace
        from vep_train.model_v2 import score_evo_v4_samples_with_rms

        torch.manual_seed(77)
        evo_cfg = EvoTowerV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=12, j_low_rank=4, hopfield_rank=4,
            use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
        )
        model = EvoTowerV6(evo_cfg).eval()
        smp = build_synthetic_evo_v6_sample(evo_cfg.to_dict(), seed=707)
        self.assertIsNotNone(smp.blosum_pca4_edge)
        smp_zero = replace(smp, blosum_pca4_edge=np.zeros_like(smp.blosum_pca4_edge))
        scores_nz, _ = score_evo_v4_samples_with_rms(
            model, torch.device("cpu"), [smp], amp_mode="none", max_tokens=512
        )
        scores_z, _ = score_evo_v4_samples_with_rms(
            model, torch.device("cpu"), [smp_zero], amp_mode="none", max_tokens=512
        )
        de_nz = scores_nz[smp.accession][0]
        de_z = scores_z[smp.accession][0]
        self.assertGreater(float(np.max(np.abs(de_nz - de_z))), 1e-4)

    def test_s3d_v4_coord_mask_defense_in_depth_and_no_symint_guard(self) -> None:
        import inspect
        from vep_train.export_pvvep import _build_synthetic_pvvep02_struct3d_sample
        from vep_train.model_v2 import collate_struct3d_v2_batch
        from vep_train.pvvep08 import _compute_s3d_v4_phys_skip_numpy

        # P0-4: Zero `int(...shape...)` concrete guards inside Struct3dTowerV4.forward
        src = inspect.getsource(Struct3dTowerV4.forward)
        self.assertNotIn("int(nbr_q.shape", src)
        self.assertNotIn("int(batch", src)

        torch.manual_seed(101)
        cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=12, partner_k_neighbors=4)
        model = Struct3dTowerV4(cfg).eval()
        smp = _build_synthetic_pvvep02_struct3d_sample(cfg.to_dict())

        # Corrupt residue 2 with coord_mask=False + stray DSSP H/E + NaN coords
        bnf = smp.base_node_feat.copy()
        bnf[2, 1] = 1.0
        bnf[2, 2] = 1.0
        cmask = smp.coord_mask.copy()
        cmask[2] = False
        coords = smp.coord_n_ca_c_o.copy()
        coords[2] = np.nan

        tors = np.zeros((smp.query_len, 9), dtype=np.float32)
        tors[2, 0] = 0.9  # sin_phi > sin(15 deg)
        tors[2, 6] = 1.0  # valid_phi=1 stray
        h_phys, j_phys = _compute_s3d_v4_phys_skip_numpy(
            base_node_feat=bnf,
            torsions_q=tors,
            coord_n_ca_c_o=coords,
            coord_mask=cmask,
            query_len=smp.query_len,
            nbr_idx=smp.nbr_idx,
            edge_mask=smp.edge_mask,
            has_3d_edge=smp.has_3d_edge,
            rev_edge_slot=smp.rev_edge_slot,
            same_chain=smp.same_chain,
            k_q=cfg.k_neighbors,
            phys_w=model.effective_phys_skip_weights().detach().cpu().numpy(),
        )
        self.assertTrue(np.all(np.isfinite(h_phys)) and np.all(np.isfinite(j_phys)))
        np.testing.assert_allclose(h_phys[2], 0.0, atol=0.0)
        np.testing.assert_allclose(j_phys[2], 0.0, atol=0.0)

        # Also verify multi-batch forward (B=1 and B=2) succeeds with finite outputs
        b1 = collate_struct3d_v2_batch([smp])
        b2 = collate_struct3d_v2_batch([smp, smp])
        with torch.no_grad():
            o1 = model(b1, return_aux=False)
            o2 = model(b2, return_aux=False)
        self.assertTrue(bool(torch.isfinite(o1.h_i).all().item()))
        self.assertTrue(bool(torch.isfinite(o2.h_i).all().item()))

    def test_shell0_dropout_sets_superres_only_when_deeper_shells_exist(self) -> None:
        from vep_train.dataset import PvvshdCorpus
        from vep_train.features import ModalityDropoutConfig
        from vep_train.pvvep08 import build_evo_v6_sample_numpy
        from vep_train.tests.test_v40_evotower import _write_synthetic_pvvshd04_corpus

        with tempfile.TemporaryDirectory() as td:
            shd_dir = Path(td) / "shards"
            _write_synthetic_pvvshd04_corpus(shd_dir)
            evo_cfg = EvoTowerV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4)
            drop_off = ModalityDropoutConfig(
                msa_col_mask_prob=0.0,
                shallow_shell_drop_prob=0.0,
                tier_probs=(0.0, 0.0, 1.0),
            )
            with PvvshdCorpus(shd_dir) as corpus:
                sample = corpus[0]
                # Multi-shell protein (FULL tier): Shell-0 dropout activates & promotes is_superres_tier=True
                rec_multi = build_evo_v6_sample_numpy(
                    sample, is_training=True, model_cfg=evo_cfg, dropout_cfg=drop_off,
                    rng=np.random.default_rng(11), masked_view_prob=0.0, shell0_dropout_prob=1.0,
                )
                self.assertTrue(rec_multi.is_superres_tier)

                # Naturally Shell-0-only protein (shells 1..4 == 0 across all tiers): MUST NOT promote is_superres_tier!
                orig_rec = sample.record.copy()
                sh_arr = orig_rec["shell_log1p_neff_v4_f16"].reshape(3, 5)
                sh_arr[:, 1:] = 0.0
                orig_rec["shell_log1p_neff_v4_f16"] = sh_arr.reshape(-1)
                sample_sh0_only = type(sample)(
                    **{f: getattr(sample, f) for f in sample.__dataclass_fields__ if f != "record"},
                    record=orig_rec,
                )
                rec_sh0 = build_evo_v6_sample_numpy(
                    sample_sh0_only, is_training=True, model_cfg=evo_cfg, dropout_cfg=drop_off,
                    rng=np.random.default_rng(11), masked_view_prob=0.0, shell0_dropout_prob=1.0,
                )
                self.assertFalse(rec_sh0.is_superres_tier)

    def test_pvvep08_export_defaults_drop_hopfield_failclosed_fusion_and_eval_loader(self) -> None:
        import os
        import subprocess
        import sys
        from vep_train.eval_disjoint_dev import _load_pytorch_checkpoint_model
        from vep_train.model_v2 import EVO_V6_MODEL_ARCH, STRUCT3D_V4_MODEL_ARCH
        from vep_train.pvvep08 import (
            MmapPvvep08Model,
            PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
            export_pvvep08_binary,
        )

        self.assertEqual(PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA, 1.0)
        torch.manual_seed(55)
        s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=12, partner_k_neighbors=4)
        evo_cfg = EvoTowerV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=12, j_low_rank=4, hopfield_rank=4)
        s3d_m = Struct3dTowerV4(s3d_cfg).eval()
        evo_m = EvoTowerV6(evo_cfg).eval()

        with tempfile.TemporaryDirectory() as td:
            s3d_ckpt = Path(td) / "s3d_v4.pt"
            evo_ckpt = Path(td) / "evo_v6.pt"
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()}, s3d_ckpt)
            torch.save({"model_arch": EVO_V6_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": evo_m.state_dict()}, evo_ckpt)

            # P1-2: eval_disjoint_dev loads both pvvep08_struct3d and pvvep08_evo
            m3, _, meta3 = _load_pytorch_checkpoint_model(s3d_ckpt, device_str="cpu")
            me, _, metae = _load_pytorch_checkpoint_model(evo_ckpt, device_str="cpu")
            self.assertIsInstance(m3, Struct3dTowerV4)
            self.assertIsInstance(me, EvoTowerV6)
            self.assertEqual(meta3["model_arch"], STRUCT3D_V4_MODEL_ARCH)
            self.assertEqual(metae["model_arch"], EVO_V6_MODEL_ARCH)

            # P0-3 + P1-4: programmatic default phys3d_alpha==1.0 and drop_hopfield==True parity
            out_bin = Path(td) / "v8_drop_hop.pvvep"
            meta = export_pvvep08_binary(
                struct3d_checkpoints=[s3d_ckpt],
                evo_checkpoints=[evo_ckpt],
                out_path=out_bin,
                drop_hopfield=True,
                parity_tol=1e-5,
            )
            self.assertEqual(meta["fusion_indel_phys3d_alpha"], 1.0)
            self.assertTrue(meta["evo_drop_hopfield"])
            with MmapPvvep08Model(out_bin) as mm:
                self.assertEqual(mm.header.fusion_indel_phys3d_alpha, 1.0)
                self.assertEqual(float(np.max(np.abs(mm.evo_members[0].tensors["hopfield_gamma"]))), 0.0)

            # P2-4: CLI export_pvvep.py rejects invalid --fusion-mode on --format pvvep08
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
            proc_bad = subprocess.run(
                [
                    sys.executable, "-m", "vep_train.export_pvvep",
                    "--format", "pvvep08",
                    "--fusion-mode", "per_residue_convex",
                    "--struct3d-checkpoints", str(s3d_ckpt),
                    "--out", str(Path(td) / "bad.pvvep"),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertIn("Unsupported --fusion-mode", proc_bad.stderr)

            # P0-3 CLI: omitting --fusion-indel-phys3d-alpha defaults to 1.0 for pvvep08
            out_cli = Path(td) / "v8_cli.pvvep"
            proc_ok = subprocess.run(
                [
                    sys.executable, "-m", "vep_train.export_pvvep",
                    "--format", "pvvep08",
                    "--fusion-mode", "v82_poe",
                    "--drop-hopfield",
                    "--struct3d-checkpoints", str(s3d_ckpt),
                    "--evo-checkpoints", str(evo_ckpt),
                    "--out", str(out_cli),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
            with MmapPvvep08Model(out_cli) as mm:
                self.assertEqual(mm.header.fusion_indel_phys3d_alpha, 1.0)
                self.assertEqual(float(np.max(np.abs(mm.evo_members[0].tensors["hopfield_gamma"]))), 0.0)

    def test_eval_disjoint_dev_preserves_evo_v6_blosum_pca4_edge(self) -> None:
        from dataclasses import replace

        from vep_train.eval_disjoint_dev import _score_evo_v2_samples_with_rms_and_pm07

        torch.manual_seed(113)
        evo_cfg = EvoTowerV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4, use_blosum_pca4_edge=True
        )
        model = EvoTowerV6(evo_cfg).eval()
        sample_nz = build_synthetic_evo_v6_sample(evo_cfg.to_dict(), seed=2091)
        sample_zero = replace(sample_nz, blosum_pca4_edge=np.zeros_like(sample_nz.blosum_pca4_edge))
        self.assertGreater(float(np.max(np.abs(sample_nz.blosum_pca4_edge))), 1e-4)

        score_nz, _, _, _, _ = _score_evo_v2_samples_with_rms_and_pm07(model, torch.device("cpu"), [sample_nz])
        score_z, _, _, _, _ = _score_evo_v2_samples_with_rms_and_pm07(model, torch.device("cpu"), [sample_zero])
        diff = float(np.max(np.abs(score_nz[sample_nz.accession][0] - score_z[sample_nz.accession][0])))
        self.assertGreater(diff, 1e-5, "_score_evo_v2_samples_with_rms_and_pm07 dropped blosum_pca4_edge")

    def test_pvvep08_v82_header_prewrite_validation_and_fusion(self) -> None:
        torch.manual_seed(8282)
        s3d_cfg = Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4)
        s3d_m = Struct3dTowerV4(s3d_cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "s3d.pt"
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": s3d_m.state_dict()}, ckpt)
            out_ok = root / "v82_poe.pvvep"
            meta = export_pvvep08_binary(
                struct3d_checkpoints=[ckpt],
                out_path=out_ok,
                fusion_mode="v82_poe",
                auto_synthetic_verify=False,
            )
            self.assertEqual(meta["fusion_mode"], "ADDITIVE_BAYESIAN_POE_V82")
            orig_bytes = out_ok.read_bytes()
            with MmapPvvep08Model(out_ok) as mm:
                self.assertEqual(mm.header.fusion_mode, int(Pvvep08FusionMode.ADDITIVE_BAYESIAN_POE_V82))

            # Retired fusion modes must fail closed BEFORE overwriting out_ok!
            for bad_mode in ("d3_eq", "d4_div_k1", "v81_fp", 0, 1, 2, 4):
                with self.assertRaises(ValueError):
                    export_pvvep08_binary(
                        struct3d_checkpoints=[ckpt],
                        out_path=out_ok,
                        fusion_mode=bad_mode,
                        auto_synthetic_verify=False,
                    )
                self.assertEqual(out_ok.read_bytes(), orig_bytes)

        # Verify legacy numpy_pvvep08_fuse_towers mode 3 fail-closed tier_scalars + gap_frac == 1.0 guard
        seq_len, k = 6, 2
        wt = np.arange(seq_len, dtype=np.int64)
        zeros_j = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)
        h = np.ones((seq_len, NUM_AA_CHANNELS), dtype=np.float32) * 0.25
        td_out = {"h_i": h, "j_ij": zeros_j, "nbr_idx": np.zeros((seq_len, k), dtype=np.int32), "edge_mask": np.zeros((seq_len, k), dtype=np.bool_)}
        all_t = np.ones((seq_len,), dtype=np.bool_)
        with self.assertRaises(ValueError):
            numpy_pvvep08_fuse_towers(
                s3d_out=td_out, evo_out=td_out, wt_aa=wt, c_3d=np.ones((seq_len,), dtype=np.float32),
                has_msa_col=all_t, tier_neff=200.0, fusion_mode=int(Pvvep08FusionMode.ADDITIVE_BAYESIAN_POE_V82),
                coord_valid=all_t, structure_modality=1, tier_scalars=None,
            )
        ts = np.array([[0.5, 0.0, 1.0, 0.0], [0.5, 1.0, 0.1, 0.0]] + [[0.5, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)
        fused = numpy_pvvep08_fuse_towers(
            s3d_out=td_out, evo_out=td_out, wt_aa=wt, c_3d=np.ones((seq_len,), dtype=np.float32),
            has_msa_col=all_t, tier_neff=200.0, fusion_mode=int(Pvvep08FusionMode.ADDITIVE_BAYESIAN_POE_V82),
            coord_valid=all_t, structure_modality=1, tier_scalars=ts,
        )
        self.assertEqual(float(fused["beta_evo"][0]), float(fused["beta_evo"][1]))


if __name__ == "__main__":
    unittest.main()
