# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic unit & integration tests for `PVVEP02-Phase1` Dual-Tower Potts GNN:
  (a) Zero gradient into `Struct3dTower` from dual/MSA losses (`INV-DT-ISOLATION-2`)
  (b) Bit-for-bit bidirectional modality isolation (`Struct3dTower` vs MSA; `EvoTower` vs 3D)
  (c) Exact two-graph additive Potts Hamiltonian & multi-mutant Delta-E (`INV-DT-HAMILTONIAN-1`)
  (d) Exact `g(active_tier_neff == 0) == 0` & column-mask-invariant active-tier `N_eff` (`INV-DT-GATE-3`)
  (e) Zero-sum gauge & reciprocal symmetry on both towers
  (f) Staged `.backward()` parity, atomic non-finite rollback, empty sub-batches, `--smoke-step`,
      strict `--resume` validation, and off-epoch `best.pt` `FULL_3_REGIME` `eval_best.json` finalization
  (g) `eval_disjoint_dev` dual-tower `.pt` round-trip & zero-PyTorch import isolation
"""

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

from vep_train.constants import (
    AA_ALPHABET,
    ModalityRegime,
    MsaSupervisionPolicy,
)
from vep_train.dataset import PvvshdCorpus
from vep_train.features import DualGraphConfig, ModalityDropoutConfig, TokenBatchConfig
from vep_train.tests.test_v12_invariants import _make_rich_sample_shard

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestDualTowerZeroTorchIsolation(unittest.TestCase):
    def test_eval_disjoint_dev_imports_zero_torch(self) -> None:
        """Additive `dual_tower_v2` dispatch in `eval_disjoint_dev.py` must keep top-level zero-PyTorch."""
        code = (
            "import sys; import vep_train.eval_disjoint_dev; "
            "assert 'torch' not in sys.modules, 'torch unexpectedly imported at top level'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestDualTowerArchitectureAndInvariants(unittest.TestCase):
    def _tiny_cfg(self, mode_str: str):
        from vep_train.model import VepModelConfig
        from vep_train.model_dual_tower import DualTowerConfig, DualTowerFusionMode

        return DualTowerConfig(
            fusion_mode=DualTowerFusionMode(mode_str),
            tower_cfg=VepModelConfig(
                hidden_dim=16,
                msg_dim=32,
                ffn_dim=32,
                j_head_hidden=16,
                global_ctx_bottleneck=16,
                num_layers=1,
                k_neighbors=8,
                dropout=0.0,
            ),
            neff_ramp_k=8.0,
            gate_hidden_dim=8,
        )

    def _make_batch_from_rich_shard(
        self,
        fusion_mode_str: str,
        *,
        is_training: bool = False,
        forced_regime: ModalityRegime | None = None,
        n_eff_full: float = 64.0,
        dropout_cfg: ModalityDropoutConfig | None = None,
        eval_msa_col_mask_prob: float = 0.0,
        seed: int = 123,
    ) -> dict:
        from vep_train.model_dual_tower import (
            DualTowerFusionMode,
            build_dual_tower_sample_numpy,
            collate_dual_tower_batch,
        )

        mode = DualTowerFusionMode(fusion_mode_str)
        gcfg = DualGraphConfig.for_k(k_neighbors=8)
        dcfg = dropout_cfg if dropout_cfg is not None else ModalityDropoutConfig(
            msa_col_mask_prob=0.25, shallow_shell_drop_prob=0.0
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _make_rich_sample_shard(root, fold_ids=[0, 0, 1, 1], n_eff_full=n_eff_full, seq_len=36)
            (root / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}),
                encoding="utf-8",
            )
            items = []
            with PvvshdCorpus(root) as corpus:
                for i in range(len(corpus)):
                    v = corpus[i]
                    rng = np.random.default_rng(seed + i)
                    items.append(
                        build_dual_tower_sample_numpy(
                            v,
                            fusion_mode=mode,
                            is_training=is_training,
                            forced_regime=forced_regime,
                            graph_cfg=gcfg,
                            dropout_cfg=dcfg,
                            rng=rng,
                            eval_msa_col_mask_prob=eval_msa_col_mask_prob,
                        )
                    )
                    del v
        return collate_dual_tower_batch(items)

    def test_zero_gradient_into_struct3d_from_dual_and_msa_losses(self) -> None:
        """(a) `L_evo` (both `L_msa_direct` and `L_dual_fused`, including `indel_dual` & Arm 2 `z_3d.detach()`)
        MUST produce strictly zero gradients on every parameter of `Struct3dTower`."""
        import torch

        from vep_train.losses import VepLossWeights
        from vep_train.model_dual_tower import DualTowerFusionMode, DualTowerPottsModel
        from vep_train.train_dual_tower import (
            DetachedStruct3dCache,
            compute_evo_loss,
            compute_struct3d_loss_and_cache,
        )

        weights = VepLossWeights(
            w_potts_wt=1.0,
            w_potts_wt_with_msa=0.0,
            wt_label_smoothing=0.08,
            w_potts_homolog=1.0,
            w_deep_kl=1.0,
            w_indel=0.25,
            w_h_l2=1.0e-3,
            w_j_l2=2.0e-2,
            tjet_loss_alpha=1.0,
            msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
        )

        for mode_str in ("factorized_pure", "factorized_crossmodal"):
            torch.manual_seed(11)
            cfg = self._tiny_cfg(mode_str)
            model = DualTowerPottsModel(cfg)
            model.train()
            batch = self._make_batch_from_rich_shard(mode_str, is_training=True, seed=17)
            # Ensure every sample gets fused loss + non-empty masked columns so gradients flow into Evo & Gate
            batch["evo_w_dual_fused"] = torch.ones_like(batch["evo_w_dual_fused"])
            batch["evo_w_msa_direct"] = torch.full_like(batch["evo_w_msa_direct"], 0.5)
            batch["msa_col_masked"][:, :6] = True
            if mode_str == "factorized_crossmodal":
                batch["evo_is_3d_free"] = torch.zeros_like(batch["evo_is_3d_free"])

            out_3d = model.forward_struct3d(batch, return_aux=True)
            _, cache_3d = compute_struct3d_loss_and_cache(
                out_3d,
                batch,
                weights,
                active_homolog_slots=(0, 1),
                keep_z_node=(cfg.fusion_mode is DualTowerFusionMode.FACTORIZED_CROSSMODAL),
            )
            # Pass LIVE (un-detached) `out_3d.z_node` into `forward_evo` to prove `EvoTower` enforces `.detach()` internally too!
            out_evo = model.forward_evo(batch, z_3d=out_3d.z_node)
            gate = model.compute_gate(
                batch["active_tier_neff"], batch["active_shell_log1p_neff"], has_msa=batch["has_msa"]
            )
            loss_evo = compute_evo_loss(
                out_evo, gate, batch, cache_3d, weights, active_homolog_slots=(0, 1)
            )
            model.zero_grad(set_to_none=True)
            loss_evo.total.backward()

            # Struct3dTower MUST receive strictly None/zero gradients
            for name, p in model.struct_tower.named_parameters():
                self.assertIsNone(
                    p.grad, msg=f"{mode_str}: Struct3dTower.{name} unexpectedly received gradient from L_evo!"
                )

            # EvoTower MUST receive finite non-zero gradients
            evo_grad_norm = sum(
                float(p.grad.detach().abs().sum().item())
                for p in model.evo_tower.parameters()
                if p.requires_grad and p.grad is not None
            )
            self.assertGreater(evo_grad_norm, 0.0, msg=f"{mode_str}: EvoTower received zero grad")

            if mode_str == "factorized_crossmodal":
                assert model.neff_gate.mlp is not None
                gate_gn = sum(
                    float(p.grad.detach().abs().sum().item())
                    for p in model.neff_gate.parameters()
                    if p.grad is not None
                )
                self.assertGreater(gate_gn, 0.0, msg="Arm 2 NeffGate received zero grad")
                assert model.evo_tower.z3d_proj is not None
                self.assertIsNotNone(model.evo_tower.z3d_proj.weight.grad)
                self.assertGreater(float(model.evo_tower.z3d_proj.weight.grad.abs().sum().item()), 0.0)

    def test_bidirectional_modality_isolation_bit_for_bit(self) -> None:
        """(b) Bit-for-bit `Struct3dTower` invariance under arbitrary MSA perturbations (incl. NaN),
        and bit-for-bit `EvoTower` invariance under arbitrary 3D coord/node/z3d perturbations
        in Arm 1 (`FACTORIZED_PURE`, all passes) and Arm 2 `MSA_ONLY` passes."""
        import torch

        from vep_train.model_dual_tower import DualTowerPottsModel

        for mode_str in ("factorized_pure", "factorized_crossmodal"):
            torch.manual_seed(23)
            cfg = self._tiny_cfg(mode_str)
            model = DualTowerPottsModel(cfg)
            model.eval()
            batch_ref = self._make_batch_from_rich_shard(mode_str, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA)

            # 1. Struct3dTower bit-for-bit invariance to MSA + regime + APC-MI perturbations (including NaN!)
            batch_msa_dirty = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch_ref.items()
            }
            batch_msa_dirty["base_node_feat"][:, :, 35:108] = float("nan")
            batch_msa_dirty["base_node_feat"][:, :, 114:117] = -999.0
            batch_msa_dirty["apc_mi_val_evo"].fill_(99.0)
            batch_msa_dirty["active_tier_neff"].fill_(9999.0)

            with torch.no_grad():
                o3_ref = model.forward_struct3d(batch_ref, return_aux=True)
                o3_dirty = model.forward_struct3d(batch_msa_dirty, return_aux=True)

            self.assertTrue(torch.equal(o3_ref.h_i, o3_dirty.h_i))
            self.assertTrue(torch.equal(o3_ref.J_ij, o3_dirty.J_ij))
            self.assertTrue(torch.equal(o3_ref.indel_logits, o3_dirty.indel_logits))
            self.assertTrue(torch.equal(o3_ref.z_node, o3_dirty.z_node))
            assert o3_ref.aux is not None and o3_dirty.aux is not None
            self.assertTrue(torch.equal(o3_ref.aux.interface_logits, o3_dirty.aux.interface_logits))
            self.assertTrue(torch.equal(o3_ref.aux.func_site_logits, o3_dirty.aux.func_site_logits))

            # 2. EvoTower bit-for-bit invariance to 3D coords/node/edge/z3d perturbations (including NaN!)
            batch_evo_ref = self._make_batch_from_rich_shard(
                mode_str,
                is_training=False,
                forced_regime=ModalityRegime.DUAL_3D_MSA if mode_str == "factorized_pure" else ModalityRegime.MSA_ONLY,
            )
            batch_3d_dirty = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch_evo_ref.items()
            }
            batch_3d_dirty["base_node_feat"][:, :, 0:35] = float("nan")
            batch_3d_dirty["base_node_feat"][:, :, 114:117] = 123.0
            batch_3d_dirty["coord_n_ca_c_o"].fill_(float("nan"))
            batch_3d_dirty["coord_mask"].fill_(True)
            batch_3d_dirty["has_3d_edge_evo"].fill_(True)
            dirty_z3d = torch.full(
                (batch_evo_ref["res_mask"].shape[0], batch_evo_ref["res_mask"].shape[1], cfg.hidden_dim),
                float("nan"),
            )

            with torch.no_grad():
                oe_ref = model.forward_evo(batch_evo_ref, z_3d=None)
                oe_dirty = model.forward_evo(batch_3d_dirty, z_3d=dirty_z3d)

            self.assertTrue(torch.equal(oe_ref.h_i, oe_dirty.h_i), msg=f"{mode_str}: EvoTower h_i leaked 3D!")
            self.assertTrue(torch.equal(oe_ref.J_ij, oe_dirty.J_ij), msg=f"{mode_str}: EvoTower J_ij leaked 3D!")
            self.assertTrue(torch.equal(oe_ref.indel_logits, oe_dirty.indel_logits))
            self.assertTrue(torch.equal(oe_ref.z_node, oe_dirty.z_node))

    def test_exact_two_graph_additive_potts_hamiltonian_and_multi_mutant(self) -> None:
        """(c) Exact `E_dual(x) == E_3d(x) + g_p * E_evo(x)`, single-mutant, multi-mutant, and `indel_dual`."""
        import torch

        from vep_train.model import (
            potts_conditional_logits,
            potts_total_energy,
            score_multi_mutant_delta_e,
            score_single_mutant_delta_e,
        )
        from vep_train.model_dual_tower import (
            DualTowerPottsModel,
            dual_tower_conditional_logits,
            dual_tower_multi_mutant_delta_e,
            dual_tower_single_mutant_delta_e,
            dual_tower_total_energy,
        )

        for mode_str in ("factorized_pure", "factorized_crossmodal"):
            torch.manual_seed(31)
            cfg = self._tiny_cfg(mode_str)
            model = DualTowerPottsModel(cfg)
            # Randomize Arm 2 gate MLP weights to verify arbitrary bounded s_p in [0.25, 1.25]
            if model.neff_gate.mlp is not None:
                with torch.no_grad():
                    for p in model.neff_gate.parameters():
                        p.normal_(0.0, 0.5)
            model.eval()

            batch = self._make_batch_from_rich_shard(mode_str, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA)
            with torch.no_grad():
                eval_dual = model.forward_eval(batch, regime=ModalityRegime.DUAL_3D_MSA, return_aux=False)
                assert eval_dual.out_3d is not None and eval_dual.out_evo is not None
                g = eval_dual.gate
                self.assertTrue(bool((g > 0.0).all().item()))

                # 1. Exact conditional logit additivity
                cond_dual = dual_tower_conditional_logits(eval_dual, batch, batch["aa_u8"])
                cond_3d = potts_conditional_logits(
                    eval_dual.out_3d.h_i, eval_dual.out_3d.J_ij, batch["nbr_idx_3d"], batch["edge_mask_3d"], batch["aa_u8"]
                )
                cond_evo = potts_conditional_logits(
                    eval_dual.out_evo.h_i, eval_dual.out_evo.J_ij, batch["nbr_idx_evo"], batch["edge_mask_evo"], batch["aa_u8"]
                )
                self.assertLess(float((cond_dual - (cond_3d + g[:, None, None] * cond_evo)).abs().max().item()), 1.0e-5)

                # 2. Exact indel additivity
                indel_expected = eval_dual.out_3d.indel_logits + g[:, None, None] * eval_dual.out_evo.indel_logits
                self.assertLess(float((eval_dual.indel_logits - indel_expected).abs().max().item()), 1.0e-6)

                # 3. Exact total energy & single-mutant Delta-E
                e_wt_dual = dual_tower_total_energy(eval_dual, batch, batch["aa_u8"])
                e_wt_3d = potts_total_energy(
                    eval_dual.out_3d.h_i, eval_dual.out_3d.J_ij, batch["nbr_idx_3d"], batch["res_mask"], batch["edge_mask_3d"], batch["aa_u8"]
                )
                e_wt_evo = potts_total_energy(
                    eval_dual.out_evo.h_i, eval_dual.out_evo.J_ij, batch["nbr_idx_evo"], batch["res_mask"], batch["edge_mask_evo"], batch["aa_u8"]
                )
                self.assertLess(float((e_wt_dual - (e_wt_3d + g * e_wt_evo)).abs().max().item()), 1.0e-4)

                de_single = dual_tower_single_mutant_delta_e(eval_dual, batch, batch["aa_u8"])
                de_s_3d = score_single_mutant_delta_e(
                    eval_dual.out_3d.h_i, eval_dual.out_3d.J_ij, batch["nbr_idx_3d"], batch["edge_mask_3d"], batch["aa_u8"]
                )
                de_s_evo = score_single_mutant_delta_e(
                    eval_dual.out_evo.h_i, eval_dual.out_evo.J_ij, batch["nbr_idx_evo"], batch["edge_mask_evo"], batch["aa_u8"]
                )
                self.assertLess(float((de_single - (de_s_3d + g[:, None, None] * de_s_evo)).abs().max().item()), 1.0e-5)

                # 4. Exact 3-site epistatic multi-mutant Delta-E == E_dual(x_mut) - E_dual(x_wt) == de_3d(M) + g_p * de_evo(M)
                wt0 = batch["aa_u8"][0].clone()
                muts = [(2, (int(wt0[2].item()) + 3) % 20), (3, (int(wt0[3].item()) + 5) % 20), (10, (int(wt0[10].item()) + 7) % 20)]
                seq_mut = batch["aa_u8"].clone()
                for pos, aa in muts:
                    seq_mut[0, pos] = aa
                e_mut_dual = dual_tower_total_energy(eval_dual, batch, seq_mut)
                de_multi_exact = float((e_mut_dual[0] - e_wt_dual[0]).item())
                de_multi_dual = dual_tower_multi_mutant_delta_e(eval_dual, batch, wt0, muts, batch_idx=0)
                de_multi_3d = score_multi_mutant_delta_e(
                    eval_dual.out_3d.h_i[0], eval_dual.out_3d.J_ij[0], batch["nbr_idx_3d"][0], batch["edge_mask_3d"][0], wt0, muts
                )
                de_multi_evo = score_multi_mutant_delta_e(
                    eval_dual.out_evo.h_i[0], eval_dual.out_evo.J_ij[0], batch["nbr_idx_evo"][0], batch["edge_mask_evo"][0], wt0, muts
                )
                self.assertAlmostEqual(de_multi_dual, de_multi_3d + float(g[0].item()) * de_multi_evo, places=5)
                self.assertAlmostEqual(de_multi_dual, de_multi_exact, places=4)

    def test_exact_gate_zero_degradation_and_column_mask_invariant_neff(self) -> None:
        """(d) Exact `g(0) == 0.0` graceful degradation on both arms + column-mask-invariant
        active-tier `N_eff` with shallow-shell drop and zero privileged FULL-tier leakage."""
        import torch

        from vep_train.model_dual_tower import (
            DualTowerFusionMode,
            DualTowerPottsModel,
            build_dual_tower_sample_numpy,
            dual_tower_conditional_logits,
            dual_tower_single_mutant_delta_e,
        )

        # 1. Gate exact g(0) == 0.0 on BOTH arms even with non-zero Arm 2 MLP weights
        for mode_str in ("factorized_pure", "factorized_crossmodal"):
            torch.manual_seed(41)
            cfg = self._tiny_cfg(mode_str)
            model = DualTowerPottsModel(cfg)
            if model.neff_gate.mlp is not None:
                with torch.no_grad():
                    for p in model.neff_gate.parameters():
                        p.normal_(0.0, 1.0)
            model.eval()

            neff_zero = torch.tensor([0.0, 0.0, 50.0], dtype=torch.float32)
            shells = torch.tensor([[0.0, 0.0, 0.0], [2.0, 1.5, 1.0], [3.0, 2.0, 1.0]], dtype=torch.float32)
            has_msa = torch.tensor([True, True, False], dtype=torch.bool)
            g = model.compute_gate(neff_zero, shells, has_msa=has_msa)
            self.assertTrue(torch.equal(g, torch.zeros_like(g)), msg=f"{mode_str}: expected exact 0.0 gate, got {g}")

            # Verify DUAL_3D_MSA degrades identically to STRUCT_3D_ONLY when active_tier_neff == 0
            batch = self._make_batch_from_rich_shard(mode_str, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA)
            batch["active_tier_neff"].zero_()
            batch["active_shell_log1p_neff"].zero_()
            with torch.no_grad():
                ev_dual = model.forward_eval(batch, regime=ModalityRegime.DUAL_3D_MSA)
                ev_3d = model.forward_eval(batch, regime=ModalityRegime.STRUCT_3D_ONLY)
                self.assertTrue(torch.equal(ev_dual.gate, torch.zeros_like(ev_dual.gate)))
                self.assertTrue(
                    torch.equal(
                        dual_tower_conditional_logits(ev_dual, batch, batch["aa_u8"]),
                        dual_tower_conditional_logits(ev_3d, batch, batch["aa_u8"]),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        dual_tower_single_mutant_delta_e(ev_dual, batch, batch["aa_u8"]),
                        dual_tower_single_mutant_delta_e(ev_3d, batch, batch["aa_u8"]),
                    )
                )
                self.assertTrue(torch.equal(ev_dual.indel_logits, ev_3d.indel_logits))

        # 2. Column-mask invariance + shallow-shell drop + zero privileged FULL-tier leakage
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _make_rich_sample_shard(root, fold_ids=[0, 1], distinct_tiers=True, n_eff_full=128.0, seq_len=36)
            (root / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}),
                encoding="utf-8",
            )
            gcfg = DualGraphConfig.for_k(k_neighbors=8)
            with PvvshdCorpus(root) as corpus:
                v = corpus[0]
                rec_unmasked = build_dual_tower_sample_numpy(
                    v,
                    fusion_mode=DualTowerFusionMode.FACTORIZED_PURE,
                    is_training=False,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    eval_msa_col_mask_prob=0.0,
                )
                rec_masked = build_dual_tower_sample_numpy(
                    v,
                    fusion_mode=DualTowerFusionMode.FACTORIZED_PURE,
                    is_training=False,
                    forced_regime=ModalityRegime.DUAL_3D_MSA,
                    graph_cfg=gcfg,
                    rng=np.random.default_rng(99),
                    eval_msa_col_mask_prob=0.50,
                )
                self.assertTrue(bool(rec_masked.msa_col_masked.any()))
                self.assertAlmostEqual(rec_unmasked.active_tier_neff, rec_masked.active_tier_neff, places=5)
                np.testing.assert_allclose(
                    rec_unmasked.active_shell_log1p_neff, rec_masked.active_shell_log1p_neff, rtol=0.0, atol=1e-6
                )

                # Shallow tier sampled (tier_probs = (1.0, 0.0, 0.0)): must use shallow N_eff (8.0), NEVER FULL (128.0)!
                rec_shallow = build_dual_tower_sample_numpy(
                    v,
                    fusion_mode=DualTowerFusionMode.FACTORIZED_PURE,
                    is_training=True,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(
                        tier_probs=(1.0, 0.0, 0.0),
                        shallow_shell_drop_prob=0.0,
                        msa_col_mask_prob=0.25,
                    ),
                    rng=np.random.default_rng(7),
                )
                self.assertAlmostEqual(rec_shallow.active_tier_neff, 8.0, places=3)

                # Shallow-shell drop on shallow tier: shell 0 zeroed & active_tier_neff strictly reduced (< 8.0)
                rec_sh_drop = build_dual_tower_sample_numpy(
                    v,
                    fusion_mode=DualTowerFusionMode.FACTORIZED_PURE,
                    is_training=True,
                    graph_cfg=gcfg,
                    dropout_cfg=ModalityDropoutConfig(
                        tier_probs=(1.0, 0.0, 0.0),
                        shallow_shell_drop_prob=1.0,
                        msa_col_mask_prob=0.25,
                    ),
                    rng=np.random.default_rng(7),
                )
                self.assertEqual(float(rec_sh_drop.active_shell_log1p_neff[0]), 0.0)
                self.assertGreater(rec_sh_drop.active_tier_neff, 0.0)
                self.assertLess(rec_sh_drop.active_tier_neff, rec_shallow.active_tier_neff)
                del v

    def test_zero_sum_gauge_and_reciprocal_symmetry_both_towers(self) -> None:
        """(e) Exact zero-sum `h_i`, double-centered `J_ij`, reciprocal transpose symmetry, and zero non-recip slots."""
        import torch

        from vep_train.model_dual_tower import DualTowerPottsModel

        for mode_str in ("factorized_pure", "factorized_crossmodal"):
            torch.manual_seed(53)
            cfg = self._tiny_cfg(mode_str)
            model = DualTowerPottsModel(cfg)
            model.eval()
            batch = self._make_batch_from_rich_shard(mode_str, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA)

            with torch.no_grad():
                ev = model.forward_eval(batch, regime=ModalityRegime.DUAL_3D_MSA)
                assert ev.out_3d is not None and ev.out_evo is not None
                for tag, out, nbr_k, em_k, rev_k in (
                    ("3d", ev.out_3d, "nbr_idx_3d", "edge_mask_3d", "rev_edge_slot_3d"),
                    ("evo", ev.out_evo, "nbr_idx_evo", "edge_mask_evo", "rev_edge_slot_evo"),
                ):
                    self.assertLess(float(out.h_i.sum(dim=-1).abs().max().item()), 1.0e-5, msg=f"{mode_str}/{tag} h sum")
                    self.assertLess(float(out.J_ij.sum(dim=-1).abs().max().item()), 1.0e-5, msg=f"{mode_str}/{tag} J col")
                    self.assertLess(float(out.J_ij.sum(dim=-2).abs().max().item()), 1.0e-5, msg=f"{mode_str}/{tag} J row")

                    nbr = batch[nbr_k]
                    em = batch[em_k]
                    rev = batch[rev_k]
                    non_recip = (rev < 0) | (~em)
                    if bool(non_recip.any().item()):
                        self.assertEqual(
                            float(out.J_ij[non_recip].abs().max().item()),
                            0.0,
                            msg=f"{mode_str}/{tag}: non-reciprocal J_ij must be 0",
                        )
                    # Check reciprocal transpose symmetry on all reciprocal edges
                    bsz, seq_len, k = nbr.shape
                    for b in range(bsz):
                        for i in range(seq_len):
                            for s in range(k):
                                r = int(rev[b, i, s].item())
                                if r >= 0 and bool(em[b, i, s].item()):
                                    j = int(nbr[b, i, s].item())
                                    diff = float((out.J_ij[b, i, s] - out.J_ij[b, j, r].T).abs().max().item())
                                    self.assertLess(diff, 1.0e-5, msg=f"{mode_str}/{tag} J asymmetry")

    def test_staged_backward_atomic_nonfinite_rollback_and_empty_subbatches(self) -> None:
        """(f1) Atomic non-finite rollback across both towers + branchless empty `has_3d`/`has_msa` sub-batches."""
        import torch

        from vep_train.losses import VepLossWeights
        from vep_train.model_dual_tower import DualTowerPottsModel
        from vep_train.train import ModelEma, build_cosine_scheduler, build_optimizer
        from vep_train.train_dual_tower import run_dual_tower_train_step

        weights = VepLossWeights(
            w_potts_wt=1.0,
            w_potts_wt_with_msa=0.0,
            wt_label_smoothing=0.08,
            w_potts_homolog=1.0,
            w_deep_kl=1.0,
            w_indel=0.25,
            w_h_l2=1.0e-3,
            w_j_l2=2.0e-2,
            tjet_loss_alpha=1.0,
            msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
        )

        torch.manual_seed(61)
        cfg = self._tiny_cfg("factorized_crossmodal")
        model = DualTowerPottsModel(cfg)
        ema = ModelEma(model, decay=0.99)
        opt = build_optimizer(model, lr=1e-3, weight_decay=1e-2)
        sched = build_cosine_scheduler(opt, warmup_steps=5, total_steps=50, lr_min_ratio=0.1)
        device = torch.device("cpu")

        batch_full = self._make_batch_from_rich_shard("factorized_crossmodal", is_training=True, seed=5)
        batch_full["msa_col_masked"][:, :4] = True

        # 1. Empty has_3d sub-batch (100% unimodal MSA-only)
        batch_no3d = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch_full.items()}
        batch_no3d["has_3d"].fill_(False)
        batch_no3d["evo_is_3d_free"].fill_(True)
        batch_no3d["evo_w_msa_direct"].fill_(1.0)
        batch_no3d["evo_w_dual_fused"].fill_(0.0)
        res_no3d = run_dual_tower_train_step(
            model=model,
            batch_cpu=batch_no3d,
            batch=batch_no3d,
            loss_weights=weights,
            grad_clip_norm=1.0,
            device=device,
            amp_enabled=False,
            use_aux=True,
            optimizer=opt,
            struct_params=model.struct_tower_parameters(),
            evo_and_gate_params=model.evo_and_gate_parameters(),
            ema=ema,
            scheduler=sched,
        )
        self.assertTrue(res_no3d.step_finite)
        self.assertFalse(res_no3d.has_3d_step)
        self.assertTrue(res_no3d.has_msa_step)
        self.assertEqual(float(res_no3d.loss_3d_total.item()), 0.0)

        # 2. Empty has_msa sub-batch (100% orphan 3D)
        batch_nomsa = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch_full.items()}
        batch_nomsa["has_msa"].fill_(False)
        res_nomsa = run_dual_tower_train_step(
            model=model,
            batch_cpu=batch_nomsa,
            batch=batch_nomsa,
            loss_weights=weights,
            grad_clip_norm=1.0,
            device=device,
            amp_enabled=False,
            use_aux=True,
            optimizer=opt,
            struct_params=model.struct_tower_parameters(),
            evo_and_gate_params=model.evo_and_gate_parameters(),
            ema=ema,
            scheduler=sched,
        )
        self.assertTrue(res_nomsa.step_finite)
        self.assertTrue(res_nomsa.has_3d_step)
        self.assertFalse(res_nomsa.has_msa_step)
        self.assertEqual(float(res_nomsa.loss_evo_total.item()), 0.0)

        # 3. Atomic all-or-nothing non-finite rollback: inject NaN into EvoTower backward AFTER finite Struct3dTower backward!
        weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_before = {k: v.detach().clone() for k, v in ema.shadow.items()}
        ema_updates_before = ema.num_updates
        sched_step_before = sched.last_epoch

        def _nan_grad_hook(_grad):
            return torch.full_like(_grad, float("nan"))

        handle = model.evo_tower.core.head_h.weight.register_hook(_nan_grad_hook)
        try:
            res_bad = run_dual_tower_train_step(
                model=model,
                batch_cpu=batch_full,
                batch=batch_full,
                loss_weights=weights,
                grad_clip_norm=1.0,
                device=device,
                amp_enabled=False,
                use_aux=True,
                optimizer=opt,
                struct_params=model.struct_tower_parameters(),
                evo_and_gate_params=model.evo_and_gate_parameters(),
                ema=ema,
                scheduler=sched,
            )
        finally:
            handle.remove()

        self.assertFalse(res_bad.step_finite)
        self.assertEqual(ema.num_updates, ema_updates_before)
        self.assertEqual(sched.last_epoch, sched_step_before)
        for p in model.parameters():
            self.assertIsNone(p.grad, msg="Non-finite rollback failed to clear all parameter gradients!")
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, weights_before[k]), msg=f"Weight {k} mutated on non-finite step!")
        for k, v in ema.shadow.items():
            self.assertTrue(torch.equal(v, ema_before[k]), msg=f"EMA {k} mutated on non-finite step!")

    def test_training_off_epoch_eval_best_finalization_resume_and_smoke_step(self) -> None:
        """(f2) End-to-end training with off-epoch `best.pt` `FULL_3_REGIME` `eval_best.json` finalization,
        `--smoke-step`, and config-verified `--resume`."""
        import torch

        from vep_train.evaluate import EvalMode
        from vep_train.model_dual_tower import DualTowerFusionMode
        from vep_train.train_dual_tower import (
            DualTowerTrainConfig,
            finalize_eval_best_json,
            is_authoritative_eval_best,
            run_dual_tower_smoke_step,
            train_dual_tower_model,
            validate_dual_tower_resume_compat,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            entry = _make_rich_sample_shard(
                shard_dir, fold_ids=[0, 0, 0, 0, 1, 1], distinct_tiers=True, n_eff_full=64.0, seq_len=36
            )
            (shard_dir / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}),
                encoding="utf-8",
            )

            cfg = self._tiny_cfg("factorized_pure")
            tcfg = DualTowerTrainConfig(
                val_fold=1,
                epochs=2,
                lr=2.0e-3,
                lr_min=1.0e-4,
                warmup_steps=2,
                ema_decay=0.9,
                amp="none",
                num_workers=0,
                eval_every=5,  # Ep 1 = full, Ep 2 = full (final epoch); we also test forced off-epoch mismatch below!
                batch=TokenBatchConfig(max_tokens=2048, max_batch_size=4, eval_max_tokens=2048),
            )

            # 1. --smoke-step pre-flight
            smoke = run_dual_tower_smoke_step(
                shards_dir=shard_dir,
                model_cfg=cfg,
                train_cfg=tcfg,
                device=torch.device("cpu"),
            )
            self.assertTrue(smoke["step_finite"])
            self.assertEqual(smoke["fusion_mode"], "factorized_pure")

            # 2. Full 2-epoch run
            out_dir = root / "run_arm1"
            summary = train_dual_tower_model(
                shards_dir=shard_dir,
                out_dir=out_dir,
                model_cfg=cfg,
                train_cfg=tcfg,
                device=torch.device("cpu"),
            )
            self.assertEqual(summary["epochs_completed"], 2)
            self.assertTrue(summary["eval_best_finalized"])
            best_pt = out_dir / "best.pt"
            last_pt = out_dir / "last.pt"
            eval_best_json = out_dir / "eval_best.json"
            self.assertTrue(best_pt.is_file())
            self.assertTrue(last_pt.is_file())
            self.assertTrue(eval_best_json.is_file())
            self.assertTrue(is_authoritative_eval_best(eval_best_json, best_pt))

            # 3. Simulate off-epoch FAST_DUAL_ONLY best.pt where eval_best.json is stale/missing -> finalize MUST repair it!
            eval_best_json.write_text(
                json.dumps({"eval_mode": EvalMode.FAST_DUAL_ONLY.value, "monotonicity_gate": {"passed": None}}),
                encoding="utf-8",
            )
            self.assertFalse(is_authoritative_eval_best(eval_best_json, best_pt))
            repaired = finalize_eval_best_json(
                out_dir=out_dir,
                model_cfg=cfg,
                shard_dir=shard_dir,
                shard_files=(entry["filename"],),
                val_metas=list(
                    __import__("vep_train.features", fromlist=["scan_corpus_metadata"]).scan_corpus_metadata(
                        shard_dir, folds={1}
                    )[1]
                ),
                device=torch.device("cpu"),
                graph_cfg=DualGraphConfig.for_k(k_neighbors=8),
                eval_max_tokens=2048,
                max_batch_size=4,
                num_workers=0,
                use_bf16=False,
            )
            self.assertIsNotNone(repaired)
            assert repaired is not None
            self.assertEqual(repaired["eval_mode"], EvalMode.FULL_3_REGIME.value)
            self.assertIsInstance(repaired["monotonicity_gate"]["passed"], bool)
            self.assertIsInstance(repaired["masked_msa_probe"], dict)
            self.assertTrue(is_authoritative_eval_best(eval_best_json, best_pt))

            # 4. Strict --resume compatibility check (rejects mismatched fusion_mode / val_fold / model_arch)
            last_ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
            validate_dual_tower_resume_compat(last_ckpt, cfg, tcfg)
            with self.assertRaises(ValueError):
                validate_dual_tower_resume_compat(last_ckpt, self._tiny_cfg("factorized_crossmodal"), tcfg)
            with self.assertRaises(ValueError):
                validate_dual_tower_resume_compat(
                    last_ckpt,
                    cfg,
                    DualTowerTrainConfig(val_fold=2, epochs=2, amp="none", num_workers=0),
                )
            bad_arch_ckpt = dict(last_ckpt)
            bad_arch_ckpt["model_arch"] = "pvvep01"
            with self.assertRaises(ValueError):
                validate_dual_tower_resume_compat(bad_arch_ckpt, cfg, tcfg)

            # 5. Resume to epoch 3 (off-epoch when eval_every=5 if epochs=4, or finalization after resume)
            tcfg_res = DualTowerTrainConfig(
                val_fold=1,
                epochs=3,
                lr=2.0e-3,
                lr_min=1.0e-4,
                warmup_steps=2,
                ema_decay=0.9,
                amp="none",
                num_workers=0,
                eval_every=5,
                batch=TokenBatchConfig(max_tokens=2048, max_batch_size=4, eval_max_tokens=2048),
            )
            res_summary = train_dual_tower_model(
                shards_dir=shard_dir,
                out_dir=out_dir,
                model_cfg=cfg,
                train_cfg=tcfg_res,
                device=torch.device("cpu"),
                resume_path=last_pt,
            )
            self.assertEqual(res_summary["epochs_completed"], 3)
            self.assertTrue(is_authoritative_eval_best(eval_best_json, best_pt))

    def test_eval_disjoint_dev_dual_tower_checkpoint_roundtrip(self) -> None:
        """(g) `eval_disjoint_dev` lazy `model_arch == 'dual_tower_v2'` dispatch works for both arms
        (EMA & raw weights, all 3 regimes, predictions CSV, and `v12_gate` with `eval_best.json`)."""
        import torch

        from vep_train.eval_disjoint_dev import evaluate_disjoint_dev
        from vep_train.model_dual_tower import DUAL_TOWER_MODEL_ARCH, DualTowerPottsModel

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = root / "pvvshd01"
            shard_dir.mkdir()
            entry = _make_rich_sample_shard(shard_dir, fold_ids=[1, 1], n_eff_full=64.0, seq_len=36)
            (shard_dir / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}),
                encoding="utf-8",
            )

            recs: list[tuple[str, str]] = []
            with PvvshdCorpus(shard_dir) as corpus:
                for i in range(len(corpus)):
                    v = corpus[i]
                    seq = "".join(AA_ALPHABET[int(c)] for c in v.aa_u8.tolist())
                    recs.append((v.accession, seq))
                    del v
            acc_s669, seq_s669 = recs[0]
            acc_clin, seq_clin = recs[1]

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
                    acc_s669, "s669", "DTS1", "P20001", len(seq_s669), 4,
                    1, "Experimental", "DTS1_A", "1.0", 1, "UniRef30", 80, "64.0",
                    100, 10, "fold_1_val", 1, "0.10", 1, "0.10", "",
                ])
                w.writerow([
                    acc_clin, "clinvar", "DTG1", "P20002", len(seq_clin), 4,
                    1, "AlphaFold", "P20002", "1.0", 1, "UniRef30", 80, "64.0",
                    101, 11, "fold_1_val", 1, "0.10", 1, "0.10", "",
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
                    w.writerow([acc_clin, "DTG1", wt, pos1, mut, lab, 2])
            (root / "manifest.json").write_text(
                json.dumps({
                    "schema_version": "VEP_DISJOINT_DEV_MANIFEST_V1",
                    "pvvshd01_shards_dir": "pvvshd01",
                    "max_id_to_proteingym_overall": 0.10,
                    "sign_conventions": {},
                }),
                encoding="utf-8",
            )
            eval_json_p = root / "eval_best.json"
            eval_json_p.write_text(
                json.dumps({"eval_mode": "full_3_regime", "monotonicity_gate": {"passed": True}}),
                encoding="utf-8",
            )

            for mode_str in ("factorized_pure", "factorized_crossmodal"):
                torch.manual_seed(71)
                cfg = self._tiny_cfg(mode_str)
                model = DualTowerPottsModel(cfg)
                raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                ema_sd = {k: (v.detach().clone() * 0.6 + 0.02) for k, v in model.state_dict().items()}
                ckpt_p = root / f"dt_{mode_str}.pt"
                torch.save(
                    {
                        "model_arch": DUAL_TOWER_MODEL_ARCH,
                        "fusion_mode": mode_str,
                        "epoch": 5,
                        "global_step": 50,
                        "model_config": cfg.to_dict(),
                        "model_state_dict": raw_sd,
                        "ema_state_dict": ema_sd,
                    },
                    ckpt_p,
                )

                preds_csv = root / f"preds_{mode_str}.csv"
                rep_ema = evaluate_disjoint_dev(
                    dev_dir=root,
                    checkpoint_path=ckpt_p,
                    device="cpu",
                    amp="none",
                    out_preds_csv=preds_csv,
                    eval_json=eval_json_p,
                )
                rep_raw = evaluate_disjoint_dev(
                    dev_dir=root,
                    checkpoint_path=ckpt_p,
                    use_raw_weights=True,
                    device="cpu",
                    amp="none",
                )

                self.assertEqual(rep_ema["model"]["backend"], "pytorch_dual_tower_v2")
                self.assertEqual(rep_ema["model"]["model_arch"], DUAL_TOWER_MODEL_ARCH)
                self.assertEqual(rep_ema["model"]["fusion_mode"], mode_str)
                self.assertEqual(rep_ema["model"]["weights_source"], "ema")
                self.assertEqual(rep_raw["model"]["weights_source"], "raw")
                self.assertEqual(rep_ema["bimodal_cohort_counts"]["s669_high_neff"], 1)
                self.assertEqual(rep_ema["v12_gate"]["checks"]["eval_monotonicity_gate"]["status"], "pass")

                for r_name in ("3d_plus_msa", "3d_only", "msa_only"):
                    self.assertEqual(rep_ema["regimes"][r_name]["s669"]["all"]["num_mutations"], 4)
                    self.assertEqual(rep_ema["regimes"][r_name]["clinvar_disjoint_50"]["all"]["num_variants"], 4)
                with preds_csv.open(encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 8)


if __name__ == "__main__":
    unittest.main()
