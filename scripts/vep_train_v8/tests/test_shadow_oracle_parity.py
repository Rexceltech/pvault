# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gates 1-4: Shadow-oracle mathematical, gradient, calibration, and byte-exact `.pvvep` parity vs frozen `vep_train`."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
from vep_train import (
    calibrate_temp_v8 as old_calib,  # type: ignore[import-not-found]
    model_v2 as old_m2,  # type: ignore[import-not-found]
    pvvep08 as old_v8,  # type: ignore[import-not-found]
    train as old_train,  # type: ignore[import-not-found]
    train_v2 as old_t2,  # type: ignore[import-not-found]
)
from vep_train.dataset import PvvshdCorpus as OldCorpus  # type: ignore[import-not-found]
from vep_train.features import (
    ModalityDropoutConfig as OldDropCfg,  # type: ignore[import-not-found]
    make_sample_rng as old_make_rng,  # type: ignore[import-not-found]
)
from vep_train.model_v2 import IndependentTowerKind as OldTowerKind  # type: ignore[import-not-found]

from ..calibration import option_a_bins as new_bins
from ..calibration.solver import calibrate_pvvep08_temperature
from ..constants import (
    EVO_V6_MODEL_ARCH,
    PVVEP08_EVO_NODE_IN_DIM,
    STRUCT3D_V4_MODEL_ARCH,
    CalibCondContext,
    CalibTargetMode,
    FusionMode,
    SelectMetric,
    TowerKind,
)
from ..data.batching import (
    collate_evo_v6_packed,
    collate_evo_v6_padded,
    collate_struct3d_batch,
    scan_corpus_metadata,
)
from ..data.evo_features import build_evo_v6_sample_numpy
from ..data.graph import make_sample_rng as new_make_rng
from ..data.shards import PvvshdCorpus as NewCorpus
from ..data.struct3d_features import (
    ModalityDropoutConfig as NewDropCfg,
    build_struct3d_v4_sample_numpy,
)
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from ..training.eval_loop import compute_select_metric, default_select_metric_for_tower, evaluate_validation
from ..training.losses import LossWeights, compute_evo_v6_losses, compute_struct3d_losses
from ..training.optim import ModelEma, MuonWithAdamW, partition_params_for_muon, seed_everything
from ..wire.export import export_pvvep08_binary
from ..wire.format import MmapPvvep08Model
from ..wire.numpy_infer import numpy_infer_pvvep08_evo, numpy_infer_pvvep08_struct3d
from ._synth_shards import write_synthetic_option_a_override, write_synthetic_pvvshd04_corpus


def _zero_aux_old_weights(
    tower_kind: Any, *, w_indel_hmm: float | None = None, w_ins_aa: float | None = None
) -> Any:
    base = old_m2.V2LossWeights.for_tower(tower_kind)
    return old_m2.V2LossWeights(
        w_potts_wt=base.w_potts_wt,
        wt_label_smoothing=base.wt_label_smoothing,
        w_homolog_nll=base.w_homolog_nll,
        w_deep_msa_kl=base.w_deep_msa_kl,
        w_indel_hmm=base.w_indel_hmm if w_indel_hmm is None else w_indel_hmm,
        w_ins_aa=base.w_ins_aa if w_ins_aa is None else w_ins_aa,
        w_gauge_l2=base.w_gauge_l2,
        w_h_l2=base.w_h_l2,
        w_j_l2=base.w_j_l2,
        w_h_gnn_l2=base.w_h_gnn_l2,
        w_unmasked_wt_kl=base.w_unmasked_wt_kl,
        tjet_loss_alpha=base.tjet_loss_alpha,
        msa_supervision_policy=base.msa_supervision_policy,
        w_aux_interface=0.0,
        w_aux_func_sites=0.0,
        w_aux_dynamics=0.0,
        w_aux_pvtopo=0.0,
        w_aux_phylo_rate=0.0,
        w_aux_burial_hse=0.0,
        w_aux_dssp_ss=0.0,
        w_aux_gnm_dynamics=0.0,
        w_aux_phys_ddg=0.0,
    )


def _old_partition_name_sets(model: torch.nn.Module) -> tuple[set[str], set[str], set[str]]:
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    m_ps, d_ps, nd_ps = old_t2.partition_params_for_muon(model)
    return (
        {id_to_name[id(p)] for p in m_ps},
        {id_to_name[id(p)] for p in d_ps},
        {id_to_name[id(p)] for p in nd_ps},
    )


def _save_dual_compatible_ckpt(path: Path, model: torch.nn.Module, arch: str, cfg_dict: dict[str, Any]) -> None:
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model_arch": arch,
            "model_config": cfg_dict,
            "epoch": 3,
            "weights_source": "ema",
            "model_state_dict": sd,
            "ema_state_dict": sd,
        },
        path,
    )


class TestShadowOracleParity(unittest.TestCase):
    def _assert_feature_parity_on_dir(self, shard_dir: Path, *, max_records: int = 6) -> None:
        old_s3d_cfg = old_v8.Struct3dTowerV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=12, partner_k_neighbors=4, max_partner_nodes=16, dropout=0.0)
        old_evo_cfg_75 = old_v8.EvoTowerV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=12, dropout=0.0, use_gauss_dca_skip=True, use_blosum_pca4_edge=False)
        old_evo_cfg_91 = old_v8.EvoTowerV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=12, dropout=0.0, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)

        old_drop = OldDropCfg(
            msa_col_mask_prob=0.25,
            shallow_shell_drop_prob=0.50,
            coord_noise_min_angstrom=0.0,
            coord_noise_max_angstrom=0.0,
        )
        new_drop = NewDropCfg(
            msa_col_mask_prob=0.25,
            shallow_shell_drop_prob=0.50,
            coord_noise_min_angstrom=0.0,
            coord_noise_max_angstrom=0.0,
        )

        old_s3d_s, new_s3d_s = [], []
        old_e75_s, new_e75_s = [], []
        old_e91_s, new_e91_s = [], []

        with OldCorpus(shard_dir) as oc, NewCorpus(shard_dir) as nc:
            self.assertEqual(len(oc), len(nc))
            n_check = min(len(oc), max_records)
            for idx in range(n_check):
                ov, nv = oc[idx], nc[idx]
                flags = int(nv.record["aux_flags"])
                if (flags & 1) != 0:
                    s_old = old_m2.build_struct3d_v2_sample_numpy(
                        ov, is_training=True, model_cfg=old_s3d_cfg, dropout_cfg=old_drop,
                        partner_dropout_prob=0.5, pocket_dropout_prob=0.5, rng=old_make_rng(42, 1, idx),
                    )
                    s_new = build_struct3d_v4_sample_numpy(
                        nv, is_training=True, k_neighbors=12, partner_k_neighbors=4, max_partner_nodes=16,
                        dropout_cfg=new_drop, partner_dropout_prob=0.5, pocket_dropout_prob=0.5, rng=new_make_rng(42, 1, idx),
                    )
                    old_s3d_s.append(s_old)
                    new_s3d_s.append(s_new)
                    self.assertEqual(float(np.max(np.abs(s_old.base_node_feat - s_new.base_node_feat))), 0.0)
                    self.assertTrue(np.array_equal(s_old.coord_mask, s_new.coord_mask))
                    self.assertTrue(np.array_equal(s_old.nbr_idx, s_new.nbr_idx))
                    self.assertTrue(np.array_equal(s_old.edge_mask, s_new.edge_mask))
                if (flags & (1 << 8)) != 0:
                    for old_ecfg, use_pca4, o_list, n_list in (
                        (old_evo_cfg_75, False, old_e75_s, new_e75_s),
                        (old_evo_cfg_91, True, old_e91_s, new_e91_s),
                    ):
                        e_old = old_v8.build_evo_v6_sample_numpy(
                            ov, is_training=True, model_cfg=old_ecfg, dropout_cfg=old_drop,
                            rng=old_make_rng(42, 1, idx), homolog_k_sub=8, decoupled_masking=True,
                            masked_view_prob=0.5, shell0_dropout_prob=0.35,
                        )
                        e_new = build_evo_v6_sample_numpy(
                            nv, is_training=True, k_neighbors=12, use_gauss_dca_skip=True, use_blosum_pca4_edge=use_pca4,
                            dropout_cfg=new_drop, rng=new_make_rng(42, 1, idx), homolog_k_sub=8, decoupled_masking=True,
                            masked_view_prob=0.5, shell0_dropout_prob=0.35,
                        )
                        o_list.append(e_old)
                        n_list.append(e_new)
                        self.assertEqual(e_new.node_feat.shape[1], PVVEP08_EVO_NODE_IN_DIM)
                        self.assertLessEqual(float(np.max(np.abs(e_old.node_feat[:, :209] - e_new.node_feat[:, :209]))), 1.0e-6)
                        self.assertLessEqual(float(np.max(np.abs(e_old.node_feat[:, 209:212] - e_new.node_feat[:, 229:232]))), 1.0e-6)
                        self.assertLessEqual(float(np.max(np.abs(e_old.node_feat[:, 212:218] - e_new.node_feat[:, 232:238]))), 1.0e-6)
                        self.assertEqual(e_old.is_superres_tier, e_new.is_superres_tier)
                        self.assertEqual(e_old.is_masked_view, e_new.is_masked_view)
                        self.assertTrue(np.array_equal(e_old.nbr_idx, e_new.nbr_idx))
                        self.assertTrue(np.array_equal(e_old.edge_mask, e_new.edge_mask))
                        if use_pca4:
                            assert e_old.blosum_pca4_edge is not None and e_new.blosum_pca4_edge is not None
                            self.assertLessEqual(float(np.max(np.abs(e_old.blosum_pca4_edge - e_new.blosum_pca4_edge))), 1.0e-6)

        if old_s3d_s:
            ob, nb = old_m2.collate_struct3d_v2_batch(old_s3d_s), collate_struct3d_batch(new_s3d_s)
            for k in ("base_node_feat", "coord_n_ca_c_o", "coord_mask", "nbr_idx", "edge_mask", "aa_u8", "homolog_aa_u8", "homolog_valid"):
                self.assertTrue(torch.equal(ob[k], nb[k]), f"Struct3dBatch mismatch on {k}")

        if old_e91_s:
            op = old_v8.collate_evo_v6_packed(old_e91_s, pad_multiple=32)
            npk = collate_evo_v6_packed(new_e91_s, pad_multiple=32)
            self.assertLessEqual(float((op["node_feat"][:, :209].float() - npk["node_feat"][:, :209].float()).abs().max().item()), 1.0e-6)
            self.assertLessEqual(float((op["node_feat"][:, 209:212].float() - npk["node_feat"][:, 229:232].float()).abs().max().item()), 1.0e-6)
            self.assertLessEqual(float((op["node_feat"][:, 212:218].float() - npk["node_feat"][:, 232:238].float()).abs().max().item()), 1.0e-6)
            for k in ("flat_edge_idx", "edge_mask", "pair_u", "pair_v", "blosum_pca4_edge", "is_superres_tier"):
                self.assertLessEqual(float((op[k].float() - npk[k].float()).abs().max().item()), 1.0e-6, f"Packed mismatch on {k}")

    def test_gate1_feature_and_data_parity_synthetic_and_real(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=1234)
            self._assert_feature_parity_on_dir(shd, max_records=6)
        real_dir = os.environ.get("PVAULT_VEP_SHARDS_DIR")
        if real_dir and Path(real_dir).is_dir():
            self._assert_feature_parity_on_dir(Path(real_dir), max_records=4)

    def test_gate2_forward_loss_grad_opt_ema_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=2026)

            # ---- (A) Struct3dTowerV4 ----
            seed_everything(7)
            old_scfg = old_v8.Struct3dTowerV4Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0,
                gpu_coord_noise_min=0.0, gpu_coord_noise_max=0.0,
            )
            new_scfg = Struct3dV4Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0,
                gpu_coord_noise_min=0.0, gpu_coord_noise_max=0.0,
            )
            m_old_s = old_v8.Struct3dTowerV4(old_scfg).train()
            m_new_s = Struct3dTowerV4(new_scfg).train()
            new_s_keys = set(m_new_s.state_dict().keys())
            m_new_s.load_state_dict({k: v for k, v in m_old_s.state_dict().items() if k in new_s_keys}, strict=True)

            # Exact Muon / AdamW-decay / AdamW-nodecay parameter partition parity (on non-aux inference params)
            om_s, od_s, ond_s = _old_partition_name_sets(m_old_s)
            n_part_s = partition_params_for_muon(m_new_s)
            self.assertEqual(om_s & new_s_keys, set(n_part_s.muon_names))
            self.assertEqual(od_s & new_s_keys, set(n_part_s.adamw_decay_names))
            self.assertEqual(ond_s & new_s_keys, set(n_part_s.adamw_nodecay_names))

            with OldCorpus(shd) as oc, NewCorpus(shd) as nc:
                ob_s = old_m2.collate_struct3d_v2_batch([
                    old_m2.build_struct3d_v2_sample_numpy(oc[i], is_training=False, model_cfg=old_scfg, dropout_cfg=OldDropCfg())
                    for i in range(3)
                ])
                nb_s = collate_struct3d_batch([
                    build_struct3d_v4_sample_numpy(nc[i], is_training=False, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout_cfg=NewDropCfg())
                    for i in range(3)
                ])

            out_os = m_old_s(ob_s, return_aux=False)
            out_ns = m_new_s(nb_s)
            self.assertLessEqual(float((out_os.h_i - out_ns.h_i).abs().max().item()), 1.0e-6)
            assert out_os.J_ij is not None and out_ns.j_ij is not None
            self.assertLessEqual(float((out_os.J_ij - out_ns.j_ij).abs().max().item()), 1.0e-6)
            self.assertLessEqual(float((out_os.indel_hmm_logits - out_ns.indel_hmm_logits).abs().max().item()), 1.0e-6)
            self.assertLessEqual(float((out_os.ins_aa_logits - out_ns.ins_aa_logits).abs().max().item()), 1.0e-6)

            olw_s = _zero_aux_old_weights(OldTowerKind.STRUCT_3D)
            nlw_s = LossWeights.for_tower(TowerKind.STRUCT3D_V4)
            obd_s = old_m2.compute_v2_tower_losses(out_os, ob_s, olw_s, tower_kind=OldTowerKind.STRUCT_3D)
            nbd_s = compute_struct3d_losses(out_ns, nb_s, nlw_s)
            o_tot_s = obd_s.total + m_old_s.compute_phys_skip_l2_anchor_loss()
            n_tot_s = nbd_s.total + m_new_s.compute_phys_skip_l2_anchor_loss()
            self.assertLessEqual(abs(float(o_tot_s.item()) - float(n_tot_s.item())), 1.0e-6)
            for ok_name, nk_name in (
                ("potts_wt_nll", "potts_wt"),
                ("potts_homolog_nll", "homolog_nll"),
                ("deep_msa_kl", "deep_msa_kl"),
                ("indel_hmm_bce", "indel_hmm"),
                ("ins_aa_kl", "ins_aa"),
                ("gauge_l2", "gauge_l2"),
            ):
                self.assertLessEqual(abs(float(getattr(obd_s, ok_name).item()) - float(getattr(nbd_s, nk_name).item())), 1.0e-6, f"s3d loss {nk_name}")

            opt_os = old_t2.MuonWithAdamW(m_old_s, muon_lr=0.02, adamw_lr=1.0e-3, muon_weight_decay=1.0e-2, adamw_weight_decay=1.0e-2)
            opt_ns = MuonWithAdamW(m_new_s, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
            ema_os = old_train.ModelEma(m_old_s, decay=0.999)
            ema_ns = ModelEma(m_new_s, decay=0.999)
            torch.autograd.backward(o_tot_s)
            torch.autograd.backward(n_tot_s)
            old_s_params = dict(m_old_s.named_parameters())
            for name, pn in m_new_s.named_parameters():
                po = old_s_params[name]
                assert po.grad is not None and pn.grad is not None
                self.assertLessEqual(float((po.grad - pn.grad).abs().max().item()), 1.0e-5, f"s3d grad {name}")
            opt_os.step()
            opt_ns.step()
            ema_os.update(m_old_s)
            ema_ns.update(m_new_s)
            for name, pn in m_new_s.named_parameters():
                po = old_s_params[name]
                self.assertLessEqual(float((po - pn).abs().max().item()), 1.0e-5, f"s3d step {name}")
                self.assertLessEqual(float((ema_os.shadow[name] - ema_ns.shadow[name]).abs().max().item()), 1.0e-5, f"s3d ema {name}")

            # ---- (B) EvoTowerV6 238D (pca4=False/True x hopfield_rank=0/8: padded vs packed parity) ----
            for use_pca4 in (False, True):
                for hop_r in (0, 8):
                    seed_everything(13 + int(use_pca4) * 10 + hop_r)
                    new_ecfg = EvoV6Config.for_hidden_dim(
                        hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                        hopfield_rank=hop_r, use_gauss_dca_skip=True, use_blosum_pca4_edge=use_pca4,
                    )
                    m_pad = EvoTowerV6(new_ecfg).train()
                    m_pck = EvoTowerV6(new_ecfg).train()
                    m_pck.load_state_dict(m_pad.state_dict(), strict=True)
                    with NewCorpus(shd) as nc:
                        ns_list = [
                            build_evo_v6_sample_numpy(
                                nc[i], is_training=True, k_neighbors=10, use_gauss_dca_skip=True,
                                use_blosum_pca4_edge=use_pca4, dropout_cfg=NewDropCfg(),
                                rng=new_make_rng(7, 1, i), shell0_dropout_prob=0.30,
                            )
                            for i in range(3)
                        ]
                    b_pad = collate_evo_v6_padded(ns_list)
                    b_pck = collate_evo_v6_packed(ns_list, pad_multiple=32)
                    out_pad = m_pad(b_pad)
                    out_pck = m_pck(b_pck)
                    if hop_r == 0:
                        self.assertIsNone(out_pad.hopfield_w)
                        self.assertIsNone(out_pck.hopfield_w)
                    else:
                        assert out_pad.hopfield_w is not None and out_pck.hopfield_w is not None
                    nlw_e = LossWeights.for_tower(TowerKind.EVO_V6)
                    bd_pad = compute_evo_v6_losses(out_pad, b_pad, nlw_e, decoupled_masking=True)
                    bd_pck = compute_evo_v6_losses(out_pck, b_pck, nlw_e, decoupled_masking=True)
                    self.assertLessEqual(abs(float(bd_pad.total.item()) - float(bd_pck.total.item())), 1.0e-5)
                    opt_pad = MuonWithAdamW(m_pad, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
                    opt_pck = MuonWithAdamW(m_pck, muon_lr=0.02, adamw_lr=1.0e-3, weight_decay=1.0e-2)
                    torch.autograd.backward(bd_pad.total)
                    torch.autograd.backward(bd_pck.total)
                    for (name, pp), (_, pk) in zip(m_pad.named_parameters(), m_pck.named_parameters(), strict=True):
                        if pp.grad is None:
                            self.assertIsNone(pk.grad, f"evo grad None mismatch {name}")
                            continue
                        assert pk.grad is not None
                        self.assertLessEqual(float((pp.grad - pk.grad).abs().max().item()), 1.0e-5, f"evo grad {name}")
                    opt_pad.step()
                    opt_pck.step()
                    for (name, pp), (_, pk) in zip(m_pad.named_parameters(), m_pck.named_parameters(), strict=True):
                        self.assertLessEqual(float((pp - pk).abs().max().item()), 1.0e-5, f"evo step {name}")

    def test_gate2b_validation_masked_probe_and_select_metric_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shd = write_synthetic_pvvshd04_corpus(Path(td) / "shards", seed=2525)
            seed_everything(29)
            old_scfg = old_v8.Struct3dTowerV4Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0,
            )
            new_scfg = Struct3dV4Config.for_hidden_dim(
                hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0,
            )
            m_old_s = old_v8.Struct3dTowerV4(old_scfg).eval()
            m_new_s = Struct3dTowerV4(new_scfg).eval()
            new_s_keys = set(m_new_s.state_dict().keys())
            m_new_s.load_state_dict({k: v for k, v in m_old_s.state_dict().items() if k in new_s_keys}, strict=True)

            osf, om_s = old_t2.scan_v2_corpus_metadata(shd, tower_kind=OldTowerKind.STRUCT_3D, folds={1}, max_partner_nodes=8)
            nsf, nm_s = scan_corpus_metadata(shd, tower_kind=TowerKind.STRUCT3D_V4, folds={1}, max_partner_nodes=8)
            ro_s = old_t2.evaluate_v2_tower_validation(
                m_old_s, shd, osf, om_s, tower_kind=OldTowerKind.STRUCT_3D, device=torch.device("cpu"), use_bf16=False,
            )
            rn_s = evaluate_validation(
                model=m_new_s, shard_dir=shd, shard_files=nsf, val_metas=nm_s,
                tower_kind=TowerKind.STRUCT3D_V4, model_cfg=new_scfg, device=torch.device("cpu"), use_bf16=False,
            )
            for k in ("val_wt_nll", "val_wt_rec", "val_homolog_nll", "val_deep_msa_kl", "val_indel_hmm_bce", "val_ins_aa_kl", "val_logit_rms"):
                self.assertLessEqual(abs(float(ro_s[k]) - float(rn_s[k])), 1.0e-5, f"s3d val {k}")
            self.assertEqual(default_select_metric_for_tower(TowerKind.STRUCT3D_V4), SelectMetric.STRUCT3D_WT_NLL)
            self.assertLessEqual(
                abs(
                    old_t2.compute_v2_select_metric(ro_s, old_t2.V2SelectMetric.STRUCT3D_WT_NLL)
                    - compute_select_metric(rn_s, SelectMetric.STRUCT3D_WT_NLL)
                ),
                1.0e-5,
            )

            seed_everything(37)
            for hop_r in (0, 8):
                new_ecfg = EvoV6Config.for_hidden_dim(
                    hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                    hopfield_rank=hop_r, use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
                )
                m_new_e = EvoTowerV6(new_ecfg).eval()
                nsf_e, nm_e = scan_corpus_metadata(shd, tower_kind=TowerKind.EVO_V6, folds={1})
                rn_e = evaluate_validation(
                    model=m_new_e, shard_dir=shd, shard_files=nsf_e, val_metas=nm_e,
                    tower_kind=TowerKind.EVO_V6, model_cfg=new_ecfg, device=torch.device("cpu"), use_bf16=False,
                )
                self.assertIsNotNone(rn_e["val_masked_msa_probe_kl"])
                for k in (
                    "val_wt_nll", "val_wt_rec", "val_homolog_nll", "val_deep_msa_kl",
                    "val_indel_hmm_bce", "val_ins_aa_kl", "val_logit_rms", "val_masked_msa_probe_kl",
                ):
                    self.assertTrue(np.isfinite(float(rn_e[k])), f"evo val {k} non-finite for hopfield_rank={hop_r}")
                self.assertEqual(default_select_metric_for_tower(TowerKind.EVO_V6), SelectMetric.EVO_MASKED_COMPOSITE)
                self.assertAlmostEqual(
                    compute_select_metric(rn_e, SelectMetric.EVO_POTTS_NLL), float(rn_e["val_homolog_nll"]), places=6
                )

    def test_gate3_option_a_calibration_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd = write_synthetic_pvvshd04_corpus(root / "shards", seed=3030)
            fo_json = write_synthetic_option_a_override(shd, root / "fo.json", skew_weights=True)

            ow, _ = old_calib.load_option_a_cell_weights(fo_json)
            nw, _ = new_bins.load_option_a_cell_weights(fo_json)
            self.assertEqual(float(np.max(np.abs(ow - nw))), 0.0)

            seed_everything(31)
            s3d_cfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0)
            s3d_m = Struct3dTowerV4(s3d_cfg).eval()
            s3d_ckpt = root / "s3d.pt"
            _save_dual_compatible_ckpt(s3d_ckpt, s3d_m, STRUCT3D_V4_MODEL_ARCH, s3d_cfg.to_dict())

            evo_cfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)
            evo_m = EvoTowerV6(evo_cfg).eval()
            evo_ckpt = root / "evo.pt"
            _save_dual_compatible_ckpt(evo_ckpt, evo_m, EVO_V6_MODEL_ARCH, evo_cfg.to_dict())

            # Struct3d in-RAM vs oracle (matching legacy cond_context=homolog) + streaming vs in-RAM
            ro_s = old_calib.calibrate_pvvep08_temperature(
                checkpoint_path=s3d_ckpt, shards_dir=shd, fold_override_path=fo_json, val_fold=1,
                target_mode=old_calib.CalibTargetMode.HOMOLOG, device_str="cpu", amp_mode="none",
            )
            rn_s = calibrate_pvvep08_temperature(
                checkpoint_path=s3d_ckpt, shards_dir=shd, fold_override_path=fo_json, val_fold=1,
                target_mode=CalibTargetMode.HOMOLOG, cond_context=CalibCondContext.HOMOLOG, device_str="cpu", amp_mode="none",
            )
            rn_s_stream = calibrate_pvvep08_temperature(
                checkpoint_path=s3d_ckpt, shards_dir=shd, fold_override_path=fo_json, val_fold=1,
                target_mode=CalibTargetMode.HOMOLOG, cond_context=CalibCondContext.HOMOLOG,
                device_str="cpu", amp_mode="none", in_ram_max_sites=20,
            )
            self.assertLess(abs(ro_s["weighted_t_star"] - rn_s["weighted_t_star"]), 1.0e-5)
            self.assertLess(abs(ro_s["t_hmm_diagnostic"] - rn_s["t_hmm_diagnostic"]), 1.0e-5)
            self.assertEqual(rn_s_stream["solver_mode"], "streaming_o1_hermite_newton")
            self.assertLess(abs(rn_s["weighted_t_star"] - rn_s_stream["weighted_t_star"]), 1.0e-4)

            # EvoTowerV6 (238D, hopfield_rank=0 and 8) in-RAM vs streaming + wt/homolog symmetry
            for hop_r in (0, 8):
                evo_c = EvoV6Config.for_hidden_dim(
                    hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                    hopfield_rank=hop_r, use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
                )
                evo_t = EvoTowerV6(evo_c).eval()
                ec_p = root / f"evo_r{hop_r}.pt"
                _save_dual_compatible_ckpt(ec_p, evo_t, EVO_V6_MODEL_ARCH, evo_c.to_dict())
                r_wt = calibrate_pvvep08_temperature(
                    checkpoint_path=ec_p, shards_dir=shd, fold_override_path=fo_json, val_fold=1,
                    target_mode=CalibTargetMode.HOMOLOG, cond_context=CalibCondContext.WT, device_str="cpu", amp_mode="none",
                )
                r_hom = calibrate_pvvep08_temperature(
                    checkpoint_path=ec_p, shards_dir=shd, fold_override_path=fo_json, val_fold=1,
                    target_mode=CalibTargetMode.HOMOLOG, cond_context=CalibCondContext.HOMOLOG, device_str="cpu", amp_mode="none",
                )
                self.assertLess(abs(float(r_wt["hom_cond_t_star"]) - float(r_hom["weighted_t_star"])), 1.0e-5)
                self.assertLess(abs(float(r_hom["wt_cond_t_star"]) - float(r_wt["weighted_t_star"])), 1.0e-5)

    def test_gate4_byte_exact_pvvep08_export_and_numpy_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd = write_synthetic_pvvshd04_corpus(root / "shards", seed=4040)
            seed_everything(41)
            s3d_cfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout=0.0)
            s3d_m = Struct3dTowerV4(s3d_cfg).eval()
            s3d_ckpt = root / "s3d.pt"
            _save_dual_compatible_ckpt(s3d_ckpt, s3d_m, STRUCT3D_V4_MODEL_ARCH, s3d_cfg.to_dict())

            # Struct3d-only binary remains byte-for-byte identical to frozen legacy oracle
            old_s3d_out = root / "old_s3d_only.pvvep"
            new_s3d_out = root / "new_s3d_only.pvvep"
            old_v8.export_pvvep08_binary(
                struct3d_checkpoints=[s3d_ckpt], evo_checkpoints=None, out_path=old_s3d_out,
                s3d_potts_temp=1.35, evo_potts_temp=0.92, fusion_indel_phys3d_alpha=1.0, auto_synthetic_verify=False,
            )
            export_pvvep08_binary(
                struct3d_checkpoints=[s3d_ckpt], evo_checkpoints=None, out_path=new_s3d_out,
                s3d_potts_temp=1.35, evo_potts_temp=0.92, fusion_mode=FusionMode.EQUAL_CONVEX_LOP,
                fusion_indel_phys3d_alpha=1.0, auto_synthetic_verify=False,
            )
            self.assertEqual(old_s3d_out.read_bytes(), new_s3d_out.read_bytes())

            # 238D EvoTowerV6 + Dual export & PyTorch<->NumPy parity across pca4 x hopfield_rank in {0, 8}
            for use_pca4 in (False, True):
                for hop_r in (0, 8):
                    evo_cfg = EvoV6Config.for_hidden_dim(
                        hidden_dim=32, num_layers=2, k_neighbors=10, dropout=0.0,
                        hopfield_rank=hop_r, use_gauss_dca_skip=True, use_blosum_pca4_edge=use_pca4,
                    )
                    evo_m = EvoTowerV6(evo_cfg).eval()
                    evo_ckpt = root / f"evo_pca{int(use_pca4)}_r{hop_r}.pt"
                    _save_dual_compatible_ckpt(evo_ckpt, evo_m, EVO_V6_MODEL_ARCH, evo_cfg.to_dict())
                    dual_path = root / f"new_dual_pca{int(use_pca4)}_r{hop_r}.pvvep"
                    export_pvvep08_binary(
                        struct3d_checkpoints=[s3d_ckpt], evo_checkpoints=[evo_ckpt], out_path=dual_path,
                        s3d_potts_temp=1.35, evo_potts_temp=0.92, fusion_mode=FusionMode.EQUAL_CONVEX_LOP,
                        fusion_indel_phys3d_alpha=1.0, auto_synthetic_verify=True,
                    )
                    with MmapPvvep08Model(dual_path) as mm, NewCorpus(shd) as nc:
                        self.assertEqual(mm.header.evo_node_in_dim, PVVEP08_EVO_NODE_IN_DIM)
                        self.assertEqual(mm.header.evo_hopfield_rank, hop_r)
                        v0 = nc[0]
                        s_smp = build_struct3d_v4_sample_numpy(v0, is_training=False, k_neighbors=10, partner_k_neighbors=4, max_partner_nodes=8, dropout_cfg=NewDropCfg())
                        e_smp = build_evo_v6_sample_numpy(v0, is_training=False, k_neighbors=10, use_gauss_dca_skip=True, use_blosum_pca4_edge=use_pca4, dropout_cfg=NewDropCfg())
                        with torch.no_grad():
                            pt_s = s3d_m(collate_struct3d_batch([s_smp]))
                            np_s = numpy_infer_pvvep08_struct3d(
                                mm, base_node_feat=s_smp.base_node_feat, coord_n_ca_c_o=s_smp.coord_n_ca_c_o,
                                coord_mask=s_smp.coord_mask, torsion_pair_contig=s_smp.torsion_pair_contig,
                                nbr_idx=s_smp.nbr_idx, edge_mask=s_smp.edge_mask, has_3d_edge=s_smp.has_3d_edge,
                                rev_edge_slot=s_smp.rev_edge_slot, same_chain=s_smp.same_chain, query_len=s_smp.query_len,
                            )
                            self.assertLess(float(np.max(np.abs(pt_s.h_i[0].numpy() - np_s.h_i))), 1.0e-5)
                            assert pt_s.j_ij is not None
                            self.assertLess(float(np.max(np.abs(pt_s.j_ij[0].numpy() - np_s.j_ij))), 1.0e-5)

                            pt_e = evo_m(collate_evo_v6_padded([e_smp]), materialize_dense_j=True)
                            np_e = numpy_infer_pvvep08_evo(
                                mm, node_feat=e_smp.node_feat, nbr_idx=e_smp.nbr_idx, edge_mask=e_smp.edge_mask,
                                rev_edge_slot=e_smp.rev_edge_slot, apc_mi_val=e_smp.apc_mi_val, gauss_dca_frob=e_smp.gauss_dca_frob,
                                is_local_seq=e_smp.is_local_seq, gauss_dca_edge_stats=e_smp.gauss_dca_edge_stats,
                                blosum_pca4_edge=e_smp.blosum_pca4_edge, gdca_u=e_smp.gdca_u, gdca_v=e_smp.gdca_v,
                                gdca_k_fwd=e_smp.gdca_k_fwd, gdca_k_rev=e_smp.gdca_k_rev, gdca_j=e_smp.gdca_j,
                            )
                            self.assertLess(float(np.max(np.abs(pt_e.h_i[0].numpy() - np_e.h_i))), 1.0e-5)
                            assert pt_e.j_ij is not None
                            self.assertLess(float(np.max(np.abs(pt_e.j_ij[0].numpy() - np_e.j_ij))), 1.0e-5)
                            if hop_r == 0:
                                self.assertIsNone(np_e.hopfield_w)
                                self.assertIsNone(np_e.hopfield_gamma_eff)
                            else:
                                assert pt_e.hopfield_w is not None and np_e.hopfield_w is not None
                                self.assertLess(float(np.max(np.abs(pt_e.hopfield_w[0].numpy() - np_e.hopfield_w))), 1.0e-5)

    def test_v81_fusion_v8_vs_legacy_pvvep08_numpy_parity(self) -> None:
        from vep_train.pvvep08_numpy import numpy_pvvep08_fuse_towers

        from ..constants import StructureModality
        from ..physics.fusion import EvoInferOutput, Struct3dInferOutput, fuse_pvvep08_towers_numpy

        rng = np.random.default_rng(20261218)
        seq_len, k = 12, 4
        wt = np.arange(seq_len, dtype=np.int64) % 20
        nbr = np.zeros((seq_len, k), dtype=np.int32)
        emask = np.zeros((seq_len, k), dtype=np.bool_)
        for i in range(seq_len):
            s = 0
            for d in (-2, -1, 1, 2):
                j = i + d
                if 0 <= j < seq_len and s < k:
                    nbr[i, s] = j
                    emask[i, s] = True
                    s += 1
        h3 = rng.normal(0.0, 0.7, size=(seq_len, 20)).astype(np.float32)
        he = rng.normal(0.0, 0.9, size=(seq_len, 20)).astype(np.float32)
        j0 = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        s3d_t = Struct3dInferOutput(h3, j0, nbr, emask, np.zeros((seq_len, 4), dtype=np.float32), np.zeros((seq_len, 20), dtype=np.float32))
        evo_t = EvoInferOutput(he, j0, nbr, emask, None, None, np.zeros((seq_len, 4), dtype=np.float32), np.zeros((seq_len, 20), dtype=np.float32))
        s3d_d = {"h_i": h3, "j_ij": j0, "nbr_idx": nbr, "edge_mask": emask}
        evo_d = {"h_i": he, "j_ij": j0, "nbr_idx": nbr, "edge_mask": emask}
        cv = np.array([True] * 10 + [False, False], dtype=np.bool_)
        plddt = np.array([0.0, 30.0, 40.0, 40.5, 41.5, 55.0, 70.0, 90.0, 35.0, 80.0, 90.0, 90.0], dtype=np.float32)
        hmc = np.array([True] * 6 + [False] * 6, dtype=np.bool_)
        zeros_c3 = np.zeros((seq_len,), dtype=np.float32)

        for mod, p_arr, neff, sh, ig3, ige in (
            (StructureModality.ALPHAFOLD, plddt, 12.0, (0.0, 1.0, 2.0, 0.5, 0.0), 0.50, 0.87),
            (StructureModality.ALPHAFOLD, plddt, 0.0, (0.0,) * 5, 0.0, 0.0),
            (StructureModality.EXPERIMENTAL, None, 2.0, (6.2166, 0.0, 0.0, 0.0, 0.0), 0.50, 0.87),
            (StructureModality.NONE, plddt, 0.0, (0.0,) * 5, 0.0, 0.0),
        ):
            v8_out = fuse_pvvep08_towers_numpy(
                s3d_out=s3d_t, evo_out=evo_t, wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc,
                tier_neff=neff, shell_log1p_neff=sh,
                fusion_mode=FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81,
                s3d_info_gain_nats=ig3, evo_info_gain_nats=ige,
                coord_valid=cv, structure_modality=mod, plddt=p_arr,
            )
            leg_out = numpy_pvvep08_fuse_towers(
                s3d_out=s3d_d, evo_out=evo_d, wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc,
                tier_neff=neff, shell_log1p_neff=sh,
                fusion_mode=int(FusionMode.FIRST_PRINCIPLES_RELIABILITY_V81),
                s3d_info_gain_nats=ig3, evo_info_gain_nats=ige,
                coord_valid=cv, structure_modality=int(mod), plddt=p_arr,
            )
            self.assertLess(float(np.max(np.abs(v8_out.c_3d - leg_out["c_3d"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.m_evo - leg_out["m_evo"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.alpha_3d - leg_out["alpha_3d"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.beta_evo - leg_out["beta_evo"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.fused_single_de_nats - leg_out["fused_single_de_nats"]))), 1.0e-6)
            self.assertLess(abs(v8_out.sigma_fused_nats - leg_out["sigma_fused_nats"]), 1.0e-6)

    def test_v82_fusion_v8_vs_legacy_pvvep08_numpy_parity(self) -> None:
        from vep_train.pvvep08_numpy import numpy_pvvep08_fuse_towers

        from ..constants import StructureModality
        from ..physics.fusion import EvoInferOutput, Struct3dInferOutput, fuse_pvvep08_towers_numpy

        rng = np.random.default_rng(20261219)
        seq_len, k = 12, 4
        wt = np.arange(seq_len, dtype=np.int64) % 20
        nbr = np.zeros((seq_len, k), dtype=np.int32)
        emask = np.zeros((seq_len, k), dtype=np.bool_)
        for i in range(seq_len):
            s = 0
            for d in (-2, -1, 1, 2):
                j = i + d
                if 0 <= j < seq_len and s < k:
                    nbr[i, s] = j
                    emask[i, s] = True
                    s += 1
        h3 = rng.normal(0.0, 0.7, size=(seq_len, 20)).astype(np.float32)
        he = rng.normal(0.0, 0.9, size=(seq_len, 20)).astype(np.float32)
        j0 = np.zeros((seq_len, k, 20, 20), dtype=np.float32)
        s3d_t = Struct3dInferOutput(h3, j0, nbr, emask, np.zeros((seq_len, 4), dtype=np.float32), np.zeros((seq_len, 20), dtype=np.float32))
        evo_t = EvoInferOutput(he, j0, nbr, emask, None, None, np.zeros((seq_len, 4), dtype=np.float32), np.zeros((seq_len, 20), dtype=np.float32))
        s3d_d = {"h_i": h3, "j_ij": j0, "nbr_idx": nbr, "edge_mask": emask}
        evo_d = {"h_i": he, "j_ij": j0, "nbr_idx": nbr, "edge_mask": emask}
        cv = np.array([True] * 10 + [False, False], dtype=np.bool_)
        plddt = np.array([0.0, 30.0, 40.0, 40.5, 41.5, 55.0, 70.0, 90.0, 35.0, 80.0, 90.0, 90.0], dtype=np.float32)
        hmc = np.array([True] * 8 + [False] * 4, dtype=np.bool_)
        ts = np.array(
            [
                [0.9, 0.0, 0.0, 0.0],
                [0.1, 1.0, 0.1, 0.0],
                [0.8, 0.0, 0.1, 0.0],
                [0.5, 0.0, 1.0, 0.0],  # gap_frac == 1.0 guard
                [0.4, float("nan"), 0.2, 0.0],
                [0.6, 0.4, 0.2, 0.0],
                [0.7, 0.2, 0.0, 0.0],
                [0.3, 0.8, 0.5, 0.0],
                [0.5, 0.1, 0.0, 0.0],
                [0.5, 0.1, 0.0, 0.0],
                [0.5, 0.1, 0.0, 0.0],
                [0.5, 0.1, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        zeros_c3 = np.zeros((seq_len,), dtype=np.float32)

        for use_s3d, use_evo, mod, p_arr, neff, sh, ig3, ige in (
            (True, True, StructureModality.ALPHAFOLD, plddt, 200.0, (0.0, 1.0, 2.0, 0.5, 0.0), 0.0, 0.0),
            (True, True, StructureModality.ALPHAFOLD, plddt, 2.0, (0.0,) * 5, 0.50, 0.87),
            (True, False, StructureModality.ALPHAFOLD, plddt, 0.0, (0.0,) * 5, 0.0, 0.0),
            (False, True, StructureModality.NONE, None, 200.0, (0.0,) * 5, 0.0, 0.0),
            (True, True, StructureModality.EXPERIMENTAL, None, 0.0, (0.0,) * 5, 0.0, 0.0),
        ):
            v8_out = fuse_pvvep08_towers_numpy(
                s3d_out=s3d_t if use_s3d else None,
                evo_out=evo_t if use_evo else None,
                wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc if use_evo else None,
                tier_neff=neff, shell_log1p_neff=sh,
                fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
                s3d_info_gain_nats=ig3, evo_info_gain_nats=ige,
                coord_valid=cv if use_s3d else None,
                structure_modality=mod if use_s3d else None,
                plddt=p_arr if use_s3d else None,
                tier_scalars=ts if use_evo else None,
            )
            leg_out = numpy_pvvep08_fuse_towers(
                s3d_out=s3d_d if use_s3d else None,
                evo_out=evo_d if use_evo else None,
                wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc if use_evo else None,
                tier_neff=neff, shell_log1p_neff=sh,
                fusion_mode=int(FusionMode.ADDITIVE_BAYESIAN_POE_V82),
                s3d_info_gain_nats=ig3, evo_info_gain_nats=ige,
                coord_valid=cv if use_s3d else None,
                structure_modality=int(mod) if use_s3d else None,
                plddt=p_arr if use_s3d else None,
                tier_scalars=ts if use_evo else None,
            )
            self.assertLess(float(np.max(np.abs(v8_out.c_3d - leg_out["c_3d"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.m_evo - leg_out["m_evo"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.alpha_3d - leg_out["alpha_3d"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.beta_evo - leg_out["beta_evo"]))), 1.0e-6)
            self.assertLess(float(np.max(np.abs(v8_out.fused_single_de_nats - leg_out["fused_single_de_nats"]))), 1.0e-6)
            self.assertLess(abs(v8_out.sigma_fused_nats - leg_out["sigma_fused_nats"]), 1.0e-6)

        with self.assertRaises(ValueError):
            numpy_pvvep08_fuse_towers(
                s3d_out=s3d_d, evo_out=evo_d, wt_aa=wt, c_3d=zeros_c3, has_msa_col=hmc,
                tier_neff=50.0, fusion_mode=int(FusionMode.ADDITIVE_BAYESIAN_POE_V82),
                coord_valid=cv, structure_modality=int(StructureModality.EXPERIMENTAL),
                tier_scalars=None,
            )


if __name__ == "__main__":
    unittest.main()
