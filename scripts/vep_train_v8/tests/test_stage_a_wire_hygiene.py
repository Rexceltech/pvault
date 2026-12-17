# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage A Track 1 regression tests: 238D #34, native hopfield_rank=0, PVG34S01 sidecar, and 4 Phase-3 hygiene fixes."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..calibration.__main__ import build_arg_parser as build_calib_parser
from ..calibration.solver import (
    MAX_AUTO_IN_RAM_SITES,
    auto_in_ram_max_sites,
    calibrate_pvvep08_temperature,
)
from ..constants import (
    EVO_V6_MODEL_ARCH,
    EVO_V8_OFF_E_IND,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_EVO_NODE_IN_DIM,
    STRUCT3D_V4_MODEL_ARCH,
    AmpDtype,
    CalibCondContext,
    CalibTargetMode,
    MsaDepthTier,
    SelectMetric,
    TowerKind,
)
from ..data.batching import collate_evo_v6_packed, collate_evo_v6_padded, collate_struct3d_batch, scan_corpus_metadata
from ..data.evo_features import _select_msa_tier, build_evo_v6_sample_numpy
from ..data.gemme34_sidecar import Pvg34s01Sidecar, verify_gemme_ind_pure_lw7
from ..data.shards import PvvshdCorpus, PvvshdShard
from ..data.struct3d_features import ModalityDropoutConfig, build_struct3d_v4_sample_numpy
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from ..training.__main__ import _parse_tier_probs, build_arg_parser as build_train_parser
from ..training.eval_loop import compute_select_metric, evaluate_masked_msa_probe, evaluate_validation
from ..training.loop import TokenBatchConfig, TrainConfig, run_smoke_step
from ..training.losses import LossWeights, compute_evo_v6_losses, compute_struct3d_losses
from ..training.optim import MuonWithAdamW, seed_everything
from ..wire.export import export_pvvep08_binary
from ..wire.format import MmapPvvep08Model
from ..wire.numpy_infer import numpy_infer_pvvep08_evo
from ._synth_shards import (
    write_pvg34s01_sidecar,
    write_synthetic_option_a_override,
    write_synthetic_pvvshd04_corpus,
)


def _save_ckpt(path: Path, model: torch.nn.Module, arch: str, cfg_dict: dict[str, object]) -> None:
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"model_arch": arch, "model_config": cfg_dict, "model_state_dict": sd, "ema_state_dict": sd}, path)


class TestStageAWireHygiene(unittest.TestCase):
    def test_238d_evo_channel_34_live_and_native_hopfield_rank_zero_vs_eight(self) -> None:
        seed_everything(901)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd = write_synthetic_pvvshd04_corpus(root / "shards", seed=901)
            cfg_r0 = EvoV6Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                hopfield_rank=0, use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
            )
            cfg_r8 = EvoV6Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                hopfield_rank=8, use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
            )
            self.assertEqual(cfg_r0.node_in_dim, PVVEP08_EVO_NODE_IN_DIM)
            m0_a, m0_b = EvoTowerV6(cfg_r0).eval(), EvoTowerV6(cfg_r0).eval()
            m8 = EvoTowerV6(cfg_r8).eval()
            self.assertIsNone(m0_a.head_hopfield)
            self.assertIsNone(m0_a.hopfield_gamma_raw)
            self.assertEqual(int(m0_a.boltz_gate_fc2.out_features), PVVEP08_EVO_BOLTZ_GATE_OUT_DIM)

            c0a, c0b, c8 = root / "e0a.pt", root / "e0b.pt", root / "e8.pt"
            _save_ckpt(c0a, m0_a, EVO_V6_MODEL_ARCH, cfg_r0.to_dict())
            _save_ckpt(c0b, m0_b, EVO_V6_MODEL_ARCH, cfg_r0.to_dict())
            _save_ckpt(c8, m8, EVO_V6_MODEL_ARCH, cfg_r8.to_dict())

            bin_r0 = root / "evo_r0_ens2.pvvep"
            bin_r8 = root / "evo_r8.pvvep"
            export_pvvep08_binary(evo_checkpoints=[c0a, c0b], out_path=bin_r0, auto_synthetic_verify=True)
            export_pvvep08_binary(evo_checkpoints=[c8], out_path=bin_r8, auto_synthetic_verify=True)

            with MmapPvvep08Model(bin_r0) as mm0, MmapPvvep08Model(bin_r8) as mm8, PvvshdCorpus(shd) as corp:
                self.assertEqual(mm0.header.evo_hopfield_rank, 0)
                self.assertEqual(mm8.header.evo_hopfield_rank, 8)
                self.assertLess(mm0.header.evo_member_stride_bytes, mm8.header.evo_member_stride_bytes)
                smp = build_evo_v6_sample_numpy(
                    corp[0], is_training=False, k_neighbors=10, use_gauss_dca_skip=True, use_blosum_pca4_edge=True
                )
                self.assertEqual(smp.node_feat.shape[1], 238)
                out0 = numpy_infer_pvvep08_evo(
                    mm0, node_feat=smp.node_feat, nbr_idx=smp.nbr_idx, edge_mask=smp.edge_mask,
                    rev_edge_slot=smp.rev_edge_slot, apc_mi_val=smp.apc_mi_val, gauss_dca_frob=smp.gauss_dca_frob,
                    is_local_seq=smp.is_local_seq, gauss_dca_edge_stats=smp.gauss_dca_edge_stats,
                    blosum_pca4_edge=smp.blosum_pca4_edge, gdca_u=smp.gdca_u, gdca_v=smp.gdca_v,
                    gdca_k_fwd=smp.gdca_k_fwd, gdca_k_rev=smp.gdca_k_rev, gdca_j=smp.gdca_j,
                )
                self.assertIsNone(out0.hopfield_w)
                self.assertIsNone(out0.hopfield_gamma_eff)
                # Perturbing #34 channel [209..229) must change h_i via 3-channel boltz_gate_fc2 + node_in
                nf_mod = smp.node_feat.copy()
                nf_mod[:, EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20] += 2.5
                out0_mod = numpy_infer_pvvep08_evo(
                    mm0, node_feat=nf_mod, nbr_idx=smp.nbr_idx, edge_mask=smp.edge_mask,
                    rev_edge_slot=smp.rev_edge_slot, apc_mi_val=smp.apc_mi_val, gauss_dca_frob=smp.gauss_dca_frob,
                    is_local_seq=smp.is_local_seq, gauss_dca_edge_stats=smp.gauss_dca_edge_stats,
                    blosum_pca4_edge=smp.blosum_pca4_edge, gdca_u=smp.gdca_u, gdca_v=smp.gdca_v,
                    gdca_k_fwd=smp.gdca_k_fwd, gdca_k_rev=smp.gdca_k_rev, gdca_j=smp.gdca_j,
                )
                self.assertGreater(float(np.max(np.abs(out0.h_i - out0_mod.h_i))), 1.0e-3)

    def test_pvg34s01_sidecar_zero_copy_crc_fail_closed_and_lw7_purity_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Corrupt pre-Wave-C shard MUST fail verify_gemme_ind_pure_lw7 without sidecar
            shd_corrupt = write_synthetic_pvvshd04_corpus(root / "shards_pre_wave_c", seed=902, corrupt_gemme_ind=True)
            with PvvshdCorpus(shd_corrupt) as corp_bad, self.assertRaisesRegex(ValueError, "LW-I-7 purity check FAILED"):
                verify_gemme_ind_pure_lw7(corp_bad)

            # Fail-closed at Evo run_smoke_step startup without sidecar
            ecfg = EvoV6Config.for_hidden_dim(hidden_dim=24, num_layers=2, k_neighbors=8, dropout=0.0, hopfield_rank=0)
            tcfg_bad = TrainConfig(
                tower_kind=TowerKind.EVO_V6, val_fold=1, epochs=1, num_workers=0, amp=AmpDtype.NONE,
                batch=TokenBatchConfig(max_tokens=64, max_batch_size=2, eval_max_tokens=64),
            )
            with self.assertRaisesRegex(ValueError, "LW-I-7 purity check FAILED"):
                run_smoke_step(shards_dir=shd_corrupt, model_cfg=ecfg, train_cfg=tcfg_bad, device=torch.device("cpu"))

            # Valid PVG34S01 pure-LW-I-7 sidecar overlays zero-copy & passes purity guard + smoke step!
            shard_p = shd_corrupt / "shard_0000.pvvshd"
            sidecar_dir = root / "sidecar_ok"
            write_pvg34s01_sidecar(shard_p, sidecar_dir, seed=903, pad_64b=True)
            with PvvshdShard(shard_p, verify_checksums=True, gemme_ind_sidecar_dir=sidecar_dir) as sh:
                assert sh.evo_gemme_ind_f16 is not None
                self.assertFalse(sh.evo_gemme_ind_f16.flags.owndata, "PVG34S01 overlay must be zero-copy mmap")
                self.assertFalse(sh.evo_gemme_ind_f16.flags.writeable)
            with PvvshdCorpus(shd_corrupt, verify_checksums=True, gemme_ind_sidecar_dir=sidecar_dir) as corp_ok:
                spread = verify_gemme_ind_pure_lw7(corp_ok)
                self.assertLessEqual(spread, 1.0e-5)
                smp_ok = build_evo_v6_sample_numpy(corp_ok[0], is_training=False, k_neighbors=8)
                g34 = corp_ok[0].gemme_ind_f16(MsaDepthTier.FULL)
                assert g34 is not None
                np.testing.assert_allclose(
                    smp_ok.node_feat[:, EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20],
                    np.clip(g34.astype(np.float32), -20.0, 20.0),
                    atol=1.0e-5,
                )

            tcfg_ok = TrainConfig(
                tower_kind=TowerKind.EVO_V6, val_fold=1, epochs=1, num_workers=0, amp=AmpDtype.NONE,
                batch=TokenBatchConfig(max_tokens=64, max_batch_size=2, eval_max_tokens=64),
                gemme_ind_sidecar_dir=str(sidecar_dir),
            )
            smoke = run_smoke_step(shards_dir=shd_corrupt, model_cfg=ecfg, train_cfg=tcfg_ok, device=torch.device("cpu"))
            self.assertTrue(smoke["step_finite"])

            # Fail-closed corruption checks on PVG34S01 header & payload CRC-32C
            for name, kw in (
                ("bad_magic", {"bad_magic": True}),
                ("bad_version", {"bad_version": True}),
                ("nonzero_reserved", {"nonzero_reserved": True}),
                ("bad_num_records", {"bad_num_records": True}),
                ("bad_num_tier_res", {"bad_num_tier_res": True}),
                ("corrupt_sec35_crc", {"corrupt_sec35_crc": True}),
                ("corrupt_payload_crc", {"corrupt_payload_crc": True}),
            ):
                bad_dir = root / f"sidecar_{name}"
                write_pvg34s01_sidecar(shard_p, bad_dir, **kw)  # type: ignore[arg-type]
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {name}"):
                    PvvshdShard(shard_p, verify_checksums=True, gemme_ind_sidecar_dir=bad_dir)

            # Truncated sidecar file fails closed
            trunc_p = root / "trunc.gemme34"
            trunc_p.write_bytes(b"PVG34S01" + b"\x00" * 16)
            with self.assertRaises(ValueError):
                Pvg34s01Sidecar(trunc_p, expected_num_records=6, expected_num_tier_res=150, expected_parent_sec35_crc32c=0)

    def test_calibration_cond_context_wt_vs_homolog_and_auto_in_ram_sizing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Mock /proc/meminfo parsing & 60M cap
            mem_hi = root / "meminfo_hi"
            mem_hi.write_text("MemTotal:       263000000 kB\nMemAvailable:   200000000 kB\n", encoding="utf-8")
            self.assertEqual(auto_in_ram_max_sites(meminfo_path=mem_hi), MAX_AUTO_IN_RAM_SITES)
            mem_mid = root / "meminfo_mid"
            mem_mid.write_text("MemAvailable:    10000000 kB\n", encoding="utf-8")
            self.assertEqual(auto_in_ram_max_sites(meminfo_path=mem_mid), int(10_000_000 * 1024 * 0.40) // 256)
            self.assertEqual(auto_in_ram_max_sites(meminfo_path=root / "missing"), 500_000)

            shd = write_synthetic_pvvshd04_corpus(root / "shards", seed=904)
            fo = write_synthetic_option_a_override(shd, root / "fo.json", skew_weights=True)
            seed_everything(904)
            ecfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0, hopfield_rank=0)
            em = EvoTowerV6(ecfg).eval()
            # Give J_ij strong positive self-AA coupling and small h_i so WT-context vs Homolog-context diverge
            with torch.no_grad():
                em.head_h.weight.mul_(0.05)
                em.head_h.bias.zero_()
                em.head_j1.weight.mul_(4.0)
                em.head_c_sym.weight.mul_(4.0)
                em.head_c_sym.bias.fill_(0.5)
            ckpt = root / "evo.pt"
            _save_ckpt(ckpt, em, EVO_V6_MODEL_ARCH, ecfg.to_dict())

            res_wt = calibrate_pvvep08_temperature(
                checkpoint_path=ckpt, shards_dir=shd, fold_override_path=fo, val_fold=1,
                target_mode=CalibTargetMode.HOMOLOG, cond_context=CalibCondContext.WT, device_str="cpu", amp_mode="none",
            )
            res_hom = calibrate_pvvep08_temperature(
                checkpoint_path=ckpt, shards_dir=shd, fold_override_path=fo, val_fold=1,
                target_mode=CalibTargetMode.HOMOLOG, cond_context=CalibCondContext.HOMOLOG, device_str="cpu", amp_mode="none",
            )
            self.assertEqual(res_wt["cond_context"], "wt")
            self.assertEqual(res_hom["cond_context"], "homolog")
            self.assertIsNotNone(res_wt["hom_cond_t_star"])
            self.assertIsNone(res_wt["wt_cond_t_star"])
            self.assertIsNotNone(res_hom["wt_cond_t_star"])
            self.assertIsNone(res_hom["hom_cond_t_star"])
            self.assertAlmostEqual(float(res_wt["hom_cond_t_star"]), float(res_hom["weighted_t_star"]), places=5)
            self.assertAlmostEqual(float(res_hom["wt_cond_t_star"]), float(res_wt["weighted_t_star"]), places=5)
            self.assertGreater(abs(float(res_wt["weighted_nll_t1"]) - float(res_hom["weighted_nll_t1"])), 1.0e-3)

            cal_args = build_calib_parser().parse_args([
                "--checkpoint", "c.pt", "--shards-dir", "s", "--fold-override", "f.json", "--out-json", "o.json",
                "--cond-context", "wt", "--in-ram-max-sites", "123456", "--gemme-ind-sidecar-dir", "/tmp/sc",
            ])
            self.assertEqual(cal_args.cond_context, "wt")
            self.assertEqual(cal_args.in_ram_max_sites, 123456)
            self.assertEqual(cal_args.gemme_ind_sidecar_dir, "/tmp/sc")

    def test_eval_loop_masked_msa_probe_kl_uses_h_i_not_j_ij(self) -> None:
        seed_everything(905)
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=905)
            sf, metas = scan_corpus_metadata(shd, tower_kind=TowerKind.EVO_V6, folds={1})
            ecfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0, hopfield_rank=0)
            m = EvoTowerV6(ecfg).eval()
            kl_base = evaluate_masked_msa_probe(
                model=m, shard_dir=shd, shard_files=sf, val_metas=metas, model_cfg=ecfg, device=torch.device("cpu")
            )["val_masked_msa_probe_kl"]
            # Perturbing J_ij head MUST leave h_i-based val_masked_msa_probe_kl bit-exact unchanged!
            with torch.no_grad():
                m.head_j1.weight.mul_(7.5)
                m.head_c_sym.weight.add_(1.5)
            kl_after_j = evaluate_masked_msa_probe(
                model=m, shard_dir=shd, shard_files=sf, val_metas=metas, model_cfg=ecfg, device=torch.device("cpu")
            )["val_masked_msa_probe_kl"]
            self.assertEqual(kl_base, kl_after_j)
            # Perturbing h_i head MUST change val_masked_msa_probe_kl!
            with torch.no_grad():
                m.head_h.weight.mul_(2.5)
            kl_after_h = evaluate_masked_msa_probe(
                model=m, shard_dir=shd, shard_files=sf, val_metas=metas, model_cfg=ecfg, device=torch.device("cpu")
            )["val_masked_msa_probe_kl"]
            self.assertNotAlmostEqual(float(kl_base), float(kl_after_h), places=4)
            self.assertEqual(compute_select_metric({"val_homolog_nll": 1.234}, SelectMetric.EVO_POTTS_NLL), 1.234)

    def test_export_boltz_mj_prior_and_default_parity_tol(self) -> None:
        seed_everything(906)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scfg = Struct3dV4Config.for_hidden_dim(hidden_dim=24, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8)
            sm = Struct3dTowerV4(scfg).eval()
            s_ckpt = root / "s3d.pt"
            _save_ckpt(s_ckpt, sm, STRUCT3D_V4_MODEL_ARCH, scfg.to_dict())

            out_bin = root / "s3d_boltz.pvvep"
            out_meta = root / "s3d_boltz.meta.json"
            meta = export_pvvep08_binary(
                struct3d_checkpoints=[s_ckpt], out_path=out_bin, out_meta_json=out_meta,
                s3d_potts_temp=1.35, s3d_boltz_mj_prior=0.10, auto_synthetic_verify=True,
            )
            self.assertAlmostEqual(float(meta["parity_tol"]), 1.0e-3, places=9)
            mj_meta = meta["s3d_boltz_mj_prior"]
            self.assertIsNotNone(mj_meta)
            self.assertAlmostEqual(float(mj_meta["effective_pre_temp_lambda_mj"]), 0.135, places=6)
            self.assertEqual(len(mj_meta["original_member_lambda_mj"]), 1)
            loaded_meta = json.loads(out_meta.read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(loaded_meta["s3d_boltz_mj_prior"]["lambda_mj"]), 0.10, places=6)

            orig_tail = sm.effective_phys_skip_weights().detach().cpu().numpy()[2:5]
            with MmapPvvep08Model(out_bin) as mm:
                slab = mm.s3d_members[0].tensors["s3d_phys_skip_weights"]
                self.assertAlmostEqual(float(slab[0]), 0.135, places=5)
                self.assertAlmostEqual(float(slab[1]), 0.135, places=5)
                np.testing.assert_allclose(slab[2:5], orig_tail, atol=1.0e-5)

    def test_struct3d_freeze_mj_skip_and_cli_flags_and_tier_probs(self) -> None:
        seed_everything(907)
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=907)
            scfg = Struct3dV4Config.for_hidden_dim(
                hidden_dim=24, num_layers=2, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8,
                dropout=0.0, freeze_mj_skip=True,
            )
            model = Struct3dTowerV4(scfg).train()
            init_raw = model.phys_skip_weight_raw.detach().clone()
            with PvvshdCorpus(shd) as corp:
                batch = collate_struct3d_batch([
                    build_struct3d_v4_sample_numpy(corp[i], is_training=False, k_neighbors=8, partner_k_neighbors=4, max_partner_nodes=8)
                    for i in range(2)
                ])
            opt = MuonWithAdamW(model, muon_lr=0.02, adamw_lr=1.0e-2, weight_decay=1.0e-2)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                out = model(batch)
                loss = compute_struct3d_losses(out, batch, LossWeights.for_tower(TowerKind.STRUCT3D_V4)).total + model.compute_phys_skip_l2_anchor_loss()
                torch.autograd.backward(loss)
                assert model.phys_skip_weight_raw.grad is not None
                self.assertEqual(float(model.phys_skip_weight_raw.grad[:2].abs().max().item()), 0.0)
                self.assertGreater(float(model.phys_skip_weight_raw.grad[2:].abs().max().item()), 0.0)
                opt.step()
            self.assertTrue(torch.equal(model.phys_skip_weight_raw[:2], init_raw[:2]))
            self.assertGreater(float((model.phys_skip_weight_raw[2:] - init_raw[2:]).abs().max().item()), 0.0)

            # Custom tier_probs=(0.15, 0.25, 0.60) sampling distribution
            drop_cfg = ModalityDropoutConfig(tier_probs=_parse_tier_probs("0.15,0.25,0.60"))
            rec_arr = np.zeros((1,), dtype=[("tier_dedup_map", np.uint8, (3,))])
            rec_arr["tier_dedup_map"][0] = np.array([0, 1, 2], dtype=np.uint8)
            rec: np.void = rec_arr[0]
            rng = np.random.Generator(np.random.PCG64(907))
            counts = {MsaDepthTier.SHALLOW: 0, MsaDepthTier.MID: 0, MsaDepthTier.FULL: 0}
            n_draws = 4000
            for _ in range(n_draws):
                counts[_select_msa_tier(rec, True, drop_cfg, rng)] += 1
            self.assertAlmostEqual(counts[MsaDepthTier.SHALLOW] / n_draws, 0.15, delta=0.03)
            self.assertAlmostEqual(counts[MsaDepthTier.MID] / n_draws, 0.25, delta=0.03)
            self.assertAlmostEqual(counts[MsaDepthTier.FULL] / n_draws, 0.60, delta=0.03)

            # Training CLI flags check
            args = build_train_parser().parse_args([
                "--train-tower", "evo_v6", "--shards-dir", "s", "--out-dir", "o",
                "--evo-tier-probs", "0.15,0.25,0.60", "--evo-hopfield-rank", "0",
                "--evo-shell0-dropout-prob", "0.20", "--w-j-l2", "0.005",
                "--lr", "5e-4", "--muon-lr", "0.015", "--gemme-ind-sidecar-dir", "/tmp/g34", "--freeze-mj-skip",
            ])
            self.assertEqual(_parse_tier_probs(args.evo_tier_probs), (0.15, 0.25, 0.60))
            self.assertEqual(args.evo_hopfield_rank, 0)
            self.assertAlmostEqual(args.evo_shell0_dropout_prob, 0.20)
            self.assertAlmostEqual(args.w_j_l2, 0.005)
            self.assertAlmostEqual(args.lr, 5.0e-4)
            self.assertAlmostEqual(args.muon_lr, 0.015)

    def test_v80_clean_dual_hopoff_nuclear_norm_coev_l2_and_eval_loop(self) -> None:
        seed_everything(908)
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=908)
            ecfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0, hopfield_rank=4)
            model = EvoTowerV6(ecfg).eval()
            with PvvshdCorpus(shd) as corp:
                recs = [
                    build_evo_v6_sample_numpy(corp[i], is_training=True, k_neighbors=10, use_gauss_dca_skip=True, rng=np.random.default_rng(908 + i))
                    for i in range(4)
                ]
            for is_packed in (False, True):
                batch = collate_evo_v6_packed(recs, pad_multiple=16) if is_packed else collate_evo_v6_padded(recs)
                with torch.no_grad():
                    out = model(batch, materialize_dense_j=False)
                assert out.hopfield_w is not None and out.hopfield_gamma_raw is not None and out.hopfield_gamma_eff is not None

                # 1. Exact Dual Hop-OFF/ON identity: loss_hom(0.5) == 0.5*loss_hom(0.0) + 0.5*loss_hom(1.0)
                lw_on = LossWeights(w_potts_wt=0.0, w_j_l2=0.008, w_j_coev_l2=0.03, w_hop_l2=0.015, w_homolog_hop_off_frac=0.0)
                lw_off = LossWeights(w_potts_wt=0.0, w_j_l2=0.008, w_j_coev_l2=0.03, w_hop_l2=0.015, w_homolog_hop_off_frac=1.0)
                lw_dual = LossWeights(w_potts_wt=0.0, w_j_l2=0.008, w_j_coev_l2=0.03, w_hop_l2=0.015, w_homolog_hop_off_frac=0.5)
                b_on = compute_evo_v6_losses(out, batch, lw_on, decoupled_masking=False)
                b_off = compute_evo_v6_losses(out, batch, lw_off, decoupled_masking=False)
                b_dual = compute_evo_v6_losses(out, batch, lw_dual, decoupled_masking=False)
                self.assertAlmostEqual(
                    float(b_dual.homolog_nll.item()),
                    0.5 * float(b_on.homolog_nll.item()) + 0.5 * float(b_off.homolog_nll.item()),
                    places=5,
                )
                out_no_hop = replace(out, hopfield_w=None, hopfield_gamma_eff=None, hopfield_gamma_raw=None)
                b_no_hop = compute_evo_v6_losses(out_no_hop, batch, lw_on, decoupled_masking=False)
                self.assertAlmostEqual(float(b_off.homolog_nll.item()), float(b_no_hop.homolog_nll.item()), places=5)

                # 2. Exact (alpha * W, alpha^-2 * gamma_pos) scale-invariance of variational nuclear norm hop_l2
                alpha = 0.25
                g_pos = F.softplus(out.hopfield_gamma_raw.to(torch.float32))
                g_pos_scaled = g_pos / (alpha * alpha)
                # Inverse softplus: log(exp(y) - 1)
                g_raw_scaled = torch.log(torch.expm1(g_pos_scaled).clamp_min(1.0e-7))
                out_scaled = replace(
                    out,
                    hopfield_w=out.hopfield_w * alpha,
                    hopfield_gamma_eff=out.hopfield_gamma_eff / (alpha * alpha),
                    hopfield_gamma_raw=g_raw_scaled,
                )
                b_scaled = compute_evo_v6_losses(out_scaled, batch, lw_dual, decoupled_masking=False)
                self.assertAlmostEqual(float(b_dual.gauge_l2.item()), float(b_scaled.gauge_l2.item()), places=5)
                self.assertAlmostEqual(float(b_dual.total.item()), float(b_scaled.total.item()), places=5)

                # 3. Differential w_j_coev_l2 > w_j_l2 strictly raises total when coev pairs exist
                lw_iso = LossWeights(w_potts_wt=0.0, w_j_l2=0.008, w_j_coev_l2=0.008, w_hop_l2=0.015, w_homolog_hop_off_frac=0.5)
                b_iso = compute_evo_v6_losses(out, batch, lw_iso, decoupled_masking=False)
                if batch["pair_mask"].any() and (batch["is_local_seq"].reshape(-1).index_select(0, batch["pair_e_fwd"]) < 0.5).any():
                    self.assertGreater(float(b_dual.total.item()), float(b_iso.total.item()))

            # 4. eval_loop Hop-OFF metrics must be bit-exact invariant to Hopfield perturbations
            sf, metas = scan_corpus_metadata(shd, tower_kind=TowerKind.EVO_V6, folds={1})
            rep0 = evaluate_validation(
                model=model, shard_dir=shd, shard_files=sf, val_metas=metas,
                tower_kind=TowerKind.EVO_V6, model_cfg=ecfg, device=torch.device("cpu"),
            )
            self.assertIsNotNone(rep0["val_homolog_nll_hopoff"])
            self.assertIsNotNone(rep0["val_wtcond_homolog_nll_t1_hopoff"])
            self.assertIsNotNone(rep0["val_wtcond_t_star_hopoff"])
            self.assertIsNotNone(rep0["val_wtcond_homolog_nll_tstar_hopoff"])
            self.assertIsNotNone(rep0["hop_gamma_mean"])
            self.assertIsNotNone(rep0["hop_eff_l2"])
            self.assertLessEqual(float(rep0["val_wtcond_homolog_nll_tstar_hopoff"]), float(rep0["val_wtcond_homolog_nll_t1_hopoff"]) + 1.0e-5)

            with torch.no_grad():
                assert model.head_hopfield is not None and model.hopfield_gamma_raw is not None
                model.head_hopfield.weight.mul_(4.0)
                model.hopfield_gamma_raw.add_(2.5)
            rep1 = evaluate_validation(
                model=model, shard_dir=shd, shard_files=sf, val_metas=metas,
                tower_kind=TowerKind.EVO_V6, model_cfg=ecfg, device=torch.device("cpu"),
            )
            self.assertAlmostEqual(float(rep0["val_homolog_nll_hopoff"]), float(rep1["val_homolog_nll_hopoff"]), places=6)
            self.assertAlmostEqual(
                float(rep0["val_wtcond_homolog_nll_tstar_hopoff"]),
                float(rep1["val_wtcond_homolog_nll_tstar_hopoff"]),
                places=6,
            )
            self.assertNotAlmostEqual(float(rep0["val_homolog_nll"]), float(rep1["val_homolog_nll"]), places=3)
            self.assertAlmostEqual(
                compute_select_metric(rep0, SelectMetric.EVO_HOPOFF_MASKED_COMPOSITE),
                float(rep0["val_homolog_nll_hopoff"]) + 0.5 * float(rep0["val_masked_msa_probe_kl"]),
                places=6,
            )
            self.assertAlmostEqual(
                compute_select_metric(rep0, SelectMetric.EVO_POTTS_NLL_HOPOFF),
                float(rep0["val_homolog_nll_hopoff"]),
                places=6,
            )

            # CLI flag parsing check
            args2 = build_train_parser().parse_args([
                "--train-tower", "evo_v6", "--shards-dir", "s", "--out-dir", "o",
                "--select-metric", "evo_hopoff_masked_composite",
                "--w-j-l2", "0.008", "--w-j-coev-l2", "0.03", "--w-hop-l2", "0.015",
                "--w-homolog-hop-off-frac", "0.50",
            ])
            self.assertEqual(args2.select_metric, "evo_hopoff_masked_composite")
            self.assertAlmostEqual(args2.w_j_coev_l2, 0.03)
            self.assertAlmostEqual(args2.w_hop_l2, 0.015)
            self.assertAlmostEqual(args2.w_homolog_hop_off_frac, 0.50)


if __name__ == "__main__":
    unittest.main()
