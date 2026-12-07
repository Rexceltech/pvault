# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive unit & integration tests for `PVVEP02` Independent Dual-Tower
(`model_v2.py`, `train_v2.py`, and additive `eval_disjoint_dev.py`)."""

from __future__ import annotations

import ast
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from vep_train.constants import (
    AA_ALPHABET,
    AuxPresenceFlags,
    MsaDepthTier,
    MsaSupervisionPolicy,
    PVVSHD_VERSION,
)
from vep_train.dataset import PvvshdCorpus
from vep_train.eval_disjoint_dev import (
    _print_summary_table,
    compute_v12_gate,
    evaluate_disjoint_dev,
    load_disjoint_dev_dataset,
)
from vep_train.tests.test_dataset import _write_synthetic_shard as _write_synthetic_v1_shard
from vep_train.tests.test_pvvshd02 import _write_v2_corpus

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _build_pvvshd02_only_dev_dir(root: Path, fold_ids: list[int] | None = None) -> Path:
    """Creates a `vep_disjoint_dev` directory with ONLY `pvvshd02/` (strictly NO `pvvshd01/`)."""
    if fold_ids is None:
        fold_ids = [1, 1, 1]
    shard_dir = root / "pvvshd02"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Record 0 is bimodal (3D+MSA+partner); make record 1 bimodal too so we have 2 bimodal dev proteins (S669 + ClinVar).
    def _make_all_bimodal(data: dict) -> None:
        pass

    _write_v2_corpus(shard_dir, fold_ids=fold_ids, mutate=_make_all_bimodal)

    # Read bimodal records from pvvshd02 (record 0 is bimodal; write a second shard with another bimodal record if needed)
    recs: list[tuple[str, str]] = []
    with PvvshdCorpus(shard_dir) as corpus:
        for i in range(len(corpus)):
            v = corpus[i]
            fl = int(v.record["aux_flags"])
            if (fl & int(AuxPresenceFlags.HAS_3D_COORDS)) and (fl & int(AuxPresenceFlags.HAS_MSA)):
                seq = "".join(AA_ALPHABET[int(c)] for c in v.aa_u8.tolist())
                recs.append((v.accession, seq))
            del v

    # Ensure we have at least 2 bimodal proteins (one S669, one ClinVar) by duplicating shard_v2_001 with distinct accession
    if len(recs) < 2:
        from vep_train.tests.test_pvvshd02 import _write_synthetic_v2_shard

        manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))

        def _rename_acc(d: dict) -> None:
            # Rename V2SYNTH_000 -> V2SYNTH_100 so accession is unique across shards
            raw = bytearray(bytes(d["accession_bytes"]))
            s0 = int(d["accession_offsets"][0])
            e0 = int(d["accession_offsets"][1])
            new_acc = b"V2SYNTH_100"
            assert len(new_acc) == (e0 - s0)
            raw[s0:e0] = new_acc
            d["accession_bytes"] = np.frombuffer(bytes(raw), dtype=np.uint8).copy()
            d["records"]["n_eff_tier_f16"][0, :] = np.float16(64.0)

        e1 = _write_synthetic_v2_shard(shard_dir, "shard_v2_001.pvvshd", fold_ids=[1], mutate=_rename_acc, shard_index=1)
        manifest["shards"].append(e1)
        (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        recs = []
        with PvvshdCorpus(shard_dir) as corpus:
            for i in range(len(corpus)):
                v = corpus[i]
                fl = int(v.record["aux_flags"])
                if (fl & int(AuxPresenceFlags.HAS_3D_COORDS)) and (fl & int(AuxPresenceFlags.HAS_MSA)):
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
            acc_s669, "s669", "V2S669", "P20001", len(seq_s669), 4,
            1, "Experimental", "V2S669_A", "1.0", 1, "UniRef30", 80, "64.0",
            100, 10, "fold_1_val", 1, "0.10", 1, "0.10", "",
        ])
        w.writerow([
            acc_clin, "clinvar", "V2CLIN", "P20002", len(seq_clin), 4,
            1, "Experimental", "V2CLIN_A", "1.0", 1, "UniRef30", 80, "64.0",
            101, 11, "fold_1_val", 1, "0.10", 1, "0.10", "",
        ])

    with (root / "s669_disjoint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["accession", "wt_aa", "pos_1based", "mut_aa", "ddg_exp"])
        for pos1, ddg in [(2, -2.5), (3, -1.0), (4, 0.2), (5, 1.4)]:
            wt = seq_s669[pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 1) % 20]
            w.writerow([acc_s669, wt, pos1, mut, ddg])

    with (root / "clinvar_disjoint_50.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["accession", "gene", "wt_aa", "pos_1based", "mut_aa", "label", "star_tier"])
        for pos1, lab in [(2, 1), (3, 1), (4, 0), (5, 0)]:
            wt = seq_clin[pos1 - 1]
            mut = AA_ALPHABET[(AA_ALPHABET.index(wt) + 2) % 20]
            w.writerow([acc_clin, "V2CLIN", wt, pos1, mut, lab, 2])

    (root / "manifest.json").write_text(
        json.dumps({
            "schema_version": "VEP_DISJOINT_DEV_MANIFEST_V1",
            "pvvshd01_shards_dir": "pvvshd01",
            "max_id_to_proteingym_overall": 0.10,
            "sign_conventions": {},
        }),
        encoding="utf-8",
    )
    assert not (root / "pvvshd01").exists()
    return root


class TestZeroTorchAndSyntaxInvariants(unittest.TestCase):
    def test_zero_torch_import_isolation(self) -> None:
        code = (
            "import sys; "
            "import vep_train.eval_disjoint_dev; "
            "assert 'torch' not in sys.modules, f'torch unexpectedly imported: {sys.modules[\"torch\"]}'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_python_310_ast_compatibility(self) -> None:
        pkg_dir = Path(__file__).resolve().parents[1]
        for path in (
            pkg_dir / "constants.py",
            pkg_dir / "model_v2.py",
            pkg_dir / "train_v2.py",
            pkg_dir / "export_pvvep.py",
            pkg_dir / "eval_disjoint_dev.py",
            Path(__file__).resolve(),
        ):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 10))

    def test_pvvshd02_only_dev_workspace_loads_without_pvvshd01(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dev_root = _build_pvvshd02_only_dev_dir(Path(td))
            with self.assertRaises(FileNotFoundError):
                load_disjoint_dev_dataset(dev_root)
            ds = load_disjoint_dev_dataset(dev_root, pvvshd_subdir="pvvshd02")
            self.assertEqual(ds.pvvshd_dir, dev_root / "pvvshd02")
            self.assertEqual(ds.pvvshd01_dir, dev_root / "pvvshd02")
            self.assertEqual(len(ds.proteins), 2)

    def test_single_tower_v12_gate_and_fail_closed_cli_args(self) -> None:
        gate_3d = compute_v12_gate({"3d_only": {}}, evaluated_regimes=("3d_only",))
        self.assertIsNone(gate_3d["core_passed"])
        self.assertFalse(gate_3d["full_promotion_passed"])
        self.assertEqual(gate_3d["checks"]["s669_all_dual_beats_3d"]["status"], "skipped_single_tower")
        self.assertEqual(gate_3d["checks"]["s669_high_neff_dual_beats_3d"]["status"], "skipped_single_tower")
        self.assertEqual(gate_3d["checks"]["clinvar_all_dual_beats_3d"]["status"], "skipped_single_tower")

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                evaluate_disjoint_dev(
                    dev_dir=td,
                    pvvep_path="a.pvvep",
                    evo_checkpoint_path="evo.pt",
                )
            with self.assertRaisesRegex(ValueError, "pvvshd_subdir"):
                evaluate_disjoint_dev(
                    dev_dir=td,
                    pvvep_path="a.pvvep",
                    pvvshd_subdir="bad",
                )


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestV2IndependentDualTowers(unittest.TestCase):
    def test_parameter_counts_and_l3_cache_budget(self) -> None:
        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
            count_v2_parameters,
        )

        s_cfg = Struct3dTowerV2Config()
        e_cfg = EvoTowerV2Config()
        self.assertEqual(s_cfg.node_in_dim, 76)
        self.assertEqual(s_cfg.edge_in_dim, 483)
        self.assertEqual(e_cfg.node_in_dim, 119)
        self.assertEqual(e_cfg.edge_in_dim, 69)

        s_counts = count_v2_parameters(Struct3dTowerV2(s_cfg))
        e_counts = count_v2_parameters(EvoTowerV2(e_cfg))
        self.assertEqual(s_counts["inference_params"], 2_225_660)
        self.assertEqual(e_counts["inference_params"], 1_675_340)
        self.assertLessEqual(s_counts["inference_params"], 2_250_000)
        combined_mib = s_counts["inference_mib_fp32"] + e_counts["inference_mib_fp32"]
        self.assertLessEqual(combined_mib, 16.0)

        # BLIS 16-lane divisibility fail-closed
        with self.assertRaises(ValueError):
            Struct3dTowerV2Config(hidden_dim=20)
        with self.assertRaises(ValueError):
            EvoTowerV2Config(hidden_dim=24)

    def test_strict_modality_isolation_partner_lifecycle_torsions_and_potts_quarantine(self) -> None:
        import torch

        from vep_train.features import ModalityDropoutConfig, make_sample_rng
        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            IndependentTowerKind,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
            V2LossWeights,
            build_evo_v2_sample_numpy,
            build_struct3d_v2_sample_numpy,
            collate_evo_v2_batch,
            collate_struct3d_v2_batch,
            compute_struct3d_v2_geom_torch,
            compute_v2_tower_losses,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Mutate partner_meta to include a residue discontinuity (10 -> 13) AND chain boundary (1 -> 2)
            def _mut_partner(d: dict) -> None:
                # 5 partner nodes: (ch1, res10), (ch1, res11), (ch1, res14 [gap!]), (ch2, res5 [chain break!]), (ch2, res6)
                p_cnt = 5
                d["records"]["partner_count"][0] = p_cnt
                rng_c = np.random.default_rng(7)
                # Place partner coords within 8 A of query coords (which are around [1,1,1])
                d["partner_coord_n_ca_c_o_f32"] = (
                    rng_c.normal(loc=2.5, scale=1.5, size=(p_cnt, 12)).astype(np.float32)
                )
                d["partner_meta_u32"] = np.array(
                    [
                        1 | (10 << 16),
                        1 | (11 << 16),
                        1 | (14 << 16),
                        2 | (5 << 16),
                        2 | (6 << 16),
                    ],
                    dtype="<u4",
                )
                # Give query realistic distinct backbone geometry so torsions are non-trivial
                l_len = int(d["records"]["seq_len"][0])
                q_c = rng_c.normal(loc=1.0, scale=2.0, size=(l_len, 12)).astype(np.float32)
                d["coord_n_ca_c_o_f32"][:l_len] = q_c

            _write_v2_corpus(root, fold_ids=[0, 1, 2], mutate=_mut_partner)

            s_cfg = Struct3dTowerV2Config.for_hidden_dim(16, num_layers=4, k_neighbors=8, partner_k_neighbors=4)
            e_cfg = EvoTowerV2Config.for_hidden_dim(16, num_layers=3, k_neighbors=8)

            with PvvshdCorpus(root) as corpus:
                v0 = corpus[0]
                s_with_p = build_struct3d_v2_sample_numpy(
                    v0, is_training=False, model_cfg=s_cfg, partner_dropout_prob=0.5, pocket_dropout_prob=0.5
                )
                # Eval strictly disables partner & pocket dropout (`INV-V2-FINITE-DROP-6`)
                self.assertEqual(s_with_p.partner_len, 5)
                self.assertGreater(float(s_with_p.base_node_feat[:36, 41:53].sum()), 0.0)

                s_no_p = build_struct3d_v2_sample_numpy(
                    v0,
                    is_training=True,
                    model_cfg=s_cfg,
                    dropout_cfg=ModalityDropoutConfig(coord_noise_min_angstrom=0.0, coord_noise_max_angstrom=0.0),
                    partner_dropout_prob=1.0,
                    pocket_dropout_prob=1.0,
                    rng=make_sample_rng(42, 1, 0),
                )
                self.assertEqual(s_no_p.partner_len, 0)
                self.assertEqual(float(s_no_p.base_node_feat[:36, 41:53].sum()), 0.0)

                # Verify cross-chain seam & partner contiguity mask
                l_q = s_with_p.query_len
                self.assertFalse(bool(s_with_p.torsion_pair_contig[l_q - 1]))  # L-1 -> L seam
                self.assertTrue(bool(s_with_p.torsion_pair_contig[l_q + 0]))   # (ch1,10)->(ch1,11)
                self.assertFalse(bool(s_with_p.torsion_pair_contig[l_q + 1]))  # (ch1,11)->(ch1,14) gap!
                self.assertFalse(bool(s_with_p.torsion_pair_contig[l_q + 2]))  # (ch1,14)->(ch2,5) chain break!
                self.assertTrue(bool(s_with_p.torsion_pair_contig[l_q + 3]))   # (ch2,5)->(ch2,6)

                # Verify partner edges have same_chain==0 and rev_edge_slot==-1
                p_edges = s_with_p.edge_mask[:, s_cfg.k_neighbors :]
                self.assertTrue(bool(p_edges.any()))
                self.assertTrue(np.all(s_with_p.same_chain[:, s_cfg.k_neighbors :] == 0.0))
                self.assertTrue(np.all(s_with_p.rev_edge_slot[:, s_cfg.k_neighbors :] == -1))

                # Verify Evo sample has zero 3D keys & EvoTowerV2 never calls compute_geom_features_torch
                e_samp = build_evo_v2_sample_numpy(v0, is_training=False, model_cfg=e_cfg)
                del v0

            b_with = collate_struct3d_v2_batch([s_with_p])
            b_no = collate_struct3d_v2_batch([s_no_p])
            # Verify query torsions with partners == query torsions without partners bit-for-bit
            t_with, e_in_with = compute_struct3d_v2_geom_torch(
                b_with["coord_n_ca_c_o"],
                b_with["coord_mask"],
                b_with["torsion_pair_contig"],
                b_with["nbr_idx"],
                b_with["edge_mask"],
                b_with["has_3d_edge"],
                b_with["rev_edge_slot"],
                b_with["same_chain"],
                num_rbf=s_cfg.num_rbf,
                max_rel_pos=s_cfg.max_rel_pos,
            )
            t_no, _ = compute_struct3d_v2_geom_torch(
                b_no["coord_n_ca_c_o"],
                b_no["coord_mask"],
                b_no["torsion_pair_contig"],
                b_no["nbr_idx"],
                b_no["edge_mask"],
                b_no["has_3d_edge"],
                b_no["rev_edge_slot"],
                b_no["same_chain"],
                num_rbf=s_cfg.num_rbf,
                max_rel_pos=s_cfg.max_rel_pos,
            )
            self.assertEqual(float((t_with[0, :l_q] - t_no[0, :l_q]).abs().max().item()), 0.0)
            # Check seam & partner discontinuity torsions strictly 0.0
            self.assertEqual(float(t_with[0, l_q - 1, [2, 3, 7]].abs().max().item()), 0.0)  # psi at L-1
            self.assertEqual(float(t_with[0, l_q, [0, 1, 4, 5, 6, 8]].abs().max().item()), 0.0)  # phi/omg at partner 0
            self.assertEqual(float(t_with[0, l_q + 2, [0, 1, 4, 5, 6, 8]].abs().max().item()), 0.0)  # gap
            self.assertEqual(float(t_with[0, l_q + 3, [0, 1, 4, 5, 6, 8]].abs().max().item()), 0.0)  # chain break
            # Check query->partner edges pin rel_pos to +max_rel_pos bucket
            rel_start = 25 * s_cfg.num_rbf + 15
            rel_end = rel_start + (2 * s_cfg.max_rel_pos + 1)
            p_active = b_with["edge_mask"][0, :, s_cfg.k_neighbors :]
            p_rel_oh = e_in_with[0, :, s_cfg.k_neighbors :, rel_start:rel_end][p_active]
            self.assertTrue(torch.all(p_rel_oh[:, -1] == 1.0))
            self.assertEqual(float(p_rel_oh[:, :-1].abs().max().item()), 0.0)

            # Verify partner node embeddings stay non-zero & static across ALL 4 MPNN layers
            torch.manual_seed(11)
            s_model = Struct3dTowerV2(s_cfg)
            s_model.eval()
            layer_partner_states: list[torch.Tensor] = []
            orig_forwards = [layer.forward_dual_mask for layer in s_model.layers]

            def _make_hook(orig_fn):
                def _wrapped(*args, **kwargs):
                    h_out, e_out = orig_fn(*args, **kwargs)
                    layer_partner_states.append(h_out[0, l_q : l_q + 5].detach().clone())
                    return h_out, e_out
                return _wrapped

            for layer, fn in zip(s_model.layers, orig_forwards):
                layer.forward_dual_mask = _make_hook(fn)  # type: ignore[method-assign]

            out_with = s_model(b_with, return_aux=True)
            self.assertEqual(len(layer_partner_states), 4)
            for idx_l, st in enumerate(layer_partner_states):
                self.assertGreater(float(st.abs().sum().item()), 0.0, msg=f"partner zeroed at layer {idx_l}")
                self.assertEqual(float((st - layer_partner_states[0]).abs().max().item()), 0.0)

            # Perturb partner coordinates -> query outputs MUST change (partner messages actually reach query!)
            b_pert = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_with.items()}
            b_pert["coord_n_ca_c_o"][0, l_q : l_q + 5] += 2.0
            out_pert = s_model(b_pert, return_aux=False)
            self.assertGreater(float((out_with.h_i - out_pert.h_i).abs().max().item()), 1.0e-5)

            # Adversarial Potts query-edge quarantine: inject partner index j >= L_q into slot 0 of query edges
            b_adv = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_with.items()}
            b_adv["nbr_idx"][0, 2, 0] = l_q + 1  # out-of-bounds for aa_u8[L_q]!
            b_adv["same_chain"][0, 2, 0] = 0.0
            out_adv = s_model(b_adv, return_aux=False)
            self.assertEqual(float(out_adv.J_ij[0, 2, 0].abs().max().item()), 0.0)
            loss_adv = compute_v2_tower_losses(
                out_adv, b_adv, V2LossWeights.for_tower(IndependentTowerKind.STRUCT_3D), tower_kind=IndependentTowerKind.STRUCT_3D
            )
            self.assertTrue(bool(torch.isfinite(loss_adv.total).item()))

            # Verify EvoTowerV2 has zero 3D keys and never invokes compute_geom_features_torch
            b_evo = collate_evo_v2_batch([e_samp])
            for forbidden in ("coord_n_ca_c_o", "coord_mask", "has_3d_edge", "partner_mask"):
                self.assertNotIn(forbidden, b_evo)
            e_model = EvoTowerV2(e_cfg)
            e_model.eval()
            with mock.patch("vep_train.features.compute_geom_features_torch", side_effect=AssertionError("3D geom called!")):
                out_e = e_model(b_evo, return_aux=True)
            self.assertEqual(out_e.aux, {})
            self.assertEqual(tuple(out_e.h_i.shape), (1, l_q, 20))
            self.assertEqual(tuple(out_e.J_ij.shape), (1, l_q, e_cfg.k_neighbors, 20, 20))
            self.assertEqual(tuple(out_e.indel_hmm_logits.shape), (1, l_q, 4))
            self.assertEqual(tuple(out_e.ins_aa_logits.shape), (1, l_q, 20))

    def test_evo_complete_column_masking_and_anti_copy_zero_gradients(self) -> None:
        import torch

        from vep_train.features import ModalityDropoutConfig, make_sample_rng
        from vep_train.model_v2 import (
            EVO_V2_MSA_ALL_DIM,
            EvoTowerV2Config,
            IndependentTowerKind,
            TowerV2Outputs,
            V2LossWeights,
            build_evo_v2_sample_numpy,
            collate_evo_v2_batch,
            compute_v2_tower_losses,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_v2_corpus(root, fold_ids=[0, 1, 2])
            e_cfg = EvoTowerV2Config.for_hidden_dim(16, num_layers=2, k_neighbors=8)
            with PvvshdCorpus(root) as corpus:
                v0 = corpus[0]
                samp = build_evo_v2_sample_numpy(
                    v0,
                    is_training=True,
                    model_cfg=e_cfg,
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.5, tier_probs=(0.0, 0.0, 1.0)),
                    rng=make_sample_rng(99, 1, 0),
                )
                del v0

            self.assertTrue(bool(samp.msa_col_masked.any()))
            self.assertFalse(samp.is_superres_tier)
            # Atomic complete masking of all 113 evo channels (including clade_jump & clade_depth!)
            self.assertEqual(float(np.abs(samp.node_feat[samp.msa_col_masked, :EVO_V2_MSA_ALL_DIM]).max()), 0.0)
            # Positional channels (113..119) remain preserved
            self.assertGreater(float(np.abs(samp.node_feat[samp.msa_col_masked, EVO_V2_MSA_ALL_DIM:]).max()), 0.0)
            # Unmasked columns retain non-zero clade_jump & clade_depth (ch 73..113)
            unmasked = ~samp.msa_col_masked
            self.assertGreater(float(np.abs(samp.node_feat[unmasked, 73:93]).max()), 0.0)
            self.assertGreater(float(np.abs(samp.node_feat[unmasked, 93:113]).max()), 0.0)

            batch = collate_evo_v2_batch([samp])
            l_q = samp.seq_len
            k = e_cfg.k_neighbors

            # Fail-closed on w_potts_wt > 0 or ALL_VALID_TOKENS for EvoTowerV2
            with self.assertRaises(ValueError):
                compute_v2_tower_losses(
                    TowerV2Outputs(
                        h_i=torch.zeros(1, l_q, 20),
                        J_ij=torch.zeros(1, l_q, k, 20, 20),
                        indel_hmm_logits=torch.zeros(1, l_q, 4),
                        ins_aa_logits=torch.zeros(1, l_q, 20),
                        aux={},
                    ),
                    batch,
                    V2LossWeights(w_potts_wt=0.1, msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY),
                    tower_kind=IndependentTowerKind.EVO_MSA,
                )

            # Verify exact ZERO gradients on unmasked FULL-tier sites, masked indel_hmm bit 1, and row_sum != 255
            h_i = torch.randn(1, l_q, 20, requires_grad=True)
            j_ij = torch.zeros(1, l_q, k, 20, 20, requires_grad=True)
            hmm_logits = torch.randn(1, l_q, 4, requires_grad=True)
            ins_logits = torch.randn(1, l_q, 20, requires_grad=True)
            lw = V2LossWeights(
                w_potts_wt=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=1.0,
                w_indel_hmm=1.0,
                w_ins_aa=1.0,
                w_gauge_l2=0.0,
                msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
            )
            # In synthetic v2 shard: site 0 has indel_valid=0 and ins_aa row_sum=0; sites 1..34 have bit 1 == 0
            out = TowerV2Outputs(h_i=h_i, J_ij=j_ij, indel_hmm_logits=hmm_logits, ins_aa_logits=ins_logits, aux={})
            bd = compute_v2_tower_losses(out, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
            bd.total.backward()

            assert h_i.grad is not None and hmm_logits.grad is not None and ins_logits.grad is not None
            unmasked_t = ~batch["msa_col_masked"][0]
            # Unmasked FULL-tier sites receive strictly ZERO gradient from deep_msa_kl, indel_hmm, ins_aa!
            self.assertEqual(float(h_i.grad[0, unmasked_t].abs().max().item()), 0.0)
            self.assertEqual(float(hmm_logits.grad[0, unmasked_t].abs().max().item()), 0.0)
            self.assertEqual(float(ins_logits.grad[0, unmasked_t].abs().max().item()), 0.0)
            # Bit 1 of indel_hmm_valid_u8 is 0 everywhere -> channel 1 grad is strictly 0.0 everywhere!
            self.assertEqual(float(hmm_logits.grad[0, :, 1].abs().max().item()), 0.0)
            # Site 0 and site L-1 have indel_ins_aa row_sum == 0 -> grad strictly 0.0!
            self.assertEqual(float(ins_logits.grad[0, 0].abs().max().item()), 0.0)
            self.assertEqual(float(ins_logits.grad[0, l_q - 1].abs().max().item()), 0.0)

            # Empty valid masks -> strictly finite 0.0 loss (zero NaN/Inf)
            empty_batch = {k_b: (v_b.clone() if isinstance(v_b, torch.Tensor) else v_b) for k_b, v_b in batch.items()}
            empty_batch["msa_col_masked"].fill_(False)
            empty_batch["is_superres_tier"].fill_(False)
            empty_batch["homolog_valid"].fill_(False)
            bd_empty = compute_v2_tower_losses(
                TowerV2Outputs(
                    h_i=torch.randn(1, l_q, 20),
                    J_ij=torch.zeros(1, l_q, k, 20, 20),
                    indel_hmm_logits=torch.randn(1, l_q, 4),
                    ins_aa_logits=torch.randn(1, l_q, 20),
                    aux={},
                ),
                empty_batch,
                V2LossWeights.for_tower(IndependentTowerKind.EVO_MSA),
                tower_kind=IndependentTowerKind.EVO_MSA,
            )
            self.assertTrue(bool(torch.isfinite(bd_empty.total).item()))
            self.assertEqual(float(bd_empty.deep_msa_kl.item()), 0.0)
            self.assertEqual(float(bd_empty.indel_hmm_bce.item()), 0.0)
            self.assertEqual(float(bd_empty.ins_aa_kl.item()), 0.0)

    def test_wt_free_rms_fusion_linearity_invariance_and_orphan_fallback(self) -> None:
        import torch

        from vep_train.model import potts_total_energy, score_multi_mutant_delta_e
        from vep_train.model_v2 import (
            compute_tower_rms_scale,
            compute_v2_neff_gate,
            score_independent_v2_late_fusion,
        )

        torch.manual_seed(13)
        l_len, k = 12, 4
        h_3d = torch.randn(l_len, 20)
        h_3d = h_3d - h_3d.mean(dim=-1, keepdim=True)
        j_3d = torch.zeros(l_len, k, 20, 20)
        h_evo = torch.randn(l_len, 20) * 3.5
        h_evo = h_evo - h_evo.mean(dim=-1, keepdim=True)
        j_evo = torch.zeros(l_len, k, 20, 20)
        nbr = torch.zeros(l_len, k, dtype=torch.long)
        emask = torch.zeros(l_len, k, dtype=torch.bool)
        rmask = torch.ones(l_len, dtype=torch.bool)
        wt_a = torch.randint(0, 20, (l_len,))
        wt_b = (wt_a + 7) % 20

        # WT-free invariance when J=0 and shift invariance for arbitrary constant shift
        sig_a = compute_tower_rms_scale(h_3d, j_3d, nbr, emask, wt_a, rmask)
        sig_b = compute_tower_rms_scale(h_3d + 17.5, j_3d, nbr, emask, wt_b, rmask)
        self.assertAlmostEqual(float(sig_a.item()), float(sig_b.item()), places=6)

        # Clamped >= 1e-3 on zero logits
        sig_zero = compute_tower_rms_scale(torch.zeros_like(h_3d), j_3d, nbr, emask, wt_a, rmask)
        self.assertAlmostEqual(float(sig_zero.item()), 1.0e-3, places=7)

        # Exact linearity across multi-mutants (D3)
        sig_e = compute_tower_rms_scale(h_evo, j_evo, nbr, emask, wt_a, rmask)
        muts = [(1, (int(wt_a[1]) + 1) % 20), (4, (int(wt_a[4]) + 2) % 20), (9, (int(wt_a[9]) + 3) % 20)]
        de_3d_m = score_multi_mutant_delta_e(h_3d, j_3d, nbr, emask, wt_a, muts)
        de_evo_m = score_multi_mutant_delta_e(h_evo, j_evo, nbr, emask, wt_a, muts)
        w = 0.75
        neff = 24.0
        g_p = compute_v2_neff_gate(neff, True)
        self.assertAlmostEqual(g_p, 24.0 / 32.0, places=12)
        fused_m = score_independent_v2_late_fusion(de_3d_m, sig_a, de_evo_m, sig_e, neff, True, fusion_weight=w)

        x_mut = wt_a.clone()
        for pos, aa in muts:
            x_mut[pos] = aa
        e_wt = float(potts_total_energy(h_3d[None], j_3d[None], nbr[None], rmask[None], emask[None], wt_a[None]).item()) / float(sig_a.item()) + w * g_p * float(potts_total_energy(h_evo[None], j_evo[None], nbr[None], rmask[None], emask[None], wt_a[None]).item()) / float(sig_e.item())
        e_mt = float(potts_total_energy(h_3d[None], j_3d[None], nbr[None], rmask[None], emask[None], x_mut[None]).item()) / float(sig_a.item()) + w * g_p * float(potts_total_energy(h_evo[None], j_evo[None], nbr[None], rmask[None], emask[None], x_mut[None]).item()) / float(sig_e.item())
        self.assertAlmostEqual(float(fused_m), e_mt - e_wt, places=5)

        # Exact g(0) == 0.0 orphan fallback (even with NaN delta_e_evo!)
        arr_3d = np.array([1.0, -2.0, 3.0], dtype=np.float32)
        arr_nan = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
        for bad_neff, has_msa in [(0.0, True), (-5.0, True), (float("nan"), True), (100.0, False)]:
            self.assertEqual(compute_v2_neff_gate(bad_neff, has_msa), 0.0)
            fb = score_independent_v2_late_fusion(arr_3d, 2.0, arr_nan, 1.5, bad_neff, has_msa)
            np.testing.assert_allclose(fb, arr_3d / 2.0, atol=1e-7)

    def test_v2_token_budget_sampler_and_v1_rejection(self) -> None:
        from vep_train.model_v2 import IndependentTowerKind
        from vep_train.train_v2 import (
            V2SampleIndexMeta,
            V2TokenBudgetBatchSampler,
            scan_v2_corpus_metadata,
        )

        metas = [
            V2SampleIndexMeta(0, i, seq_len=100 + 80 * (i % 8), partner_count=50 * (i % 5), stratum=1, fold_id=0, has_3d=True, has_msa=True)
            for i in range(40)
        ]
        max_tokens = 1024
        crop = 512
        for kind in (IndependentTowerKind.STRUCT_3D, IndependentTowerKind.EVO_MSA):
            sampler = V2TokenBudgetBatchSampler(
                metas=metas,
                tower_kind=kind,
                max_tokens=max_tokens,
                max_batch_size=16,
                max_effective_len=crop,
                shuffle=True,
                seed=7,
            )
            batches = sampler.build_batches()
            self.assertGreater(len(batches), 0)
            for b in batches:
                max_eff = max(
                    min(metas[i].seq_len, crop) + (metas[i].partner_count if kind is IndependentTowerKind.STRUCT_3D else 0)
                    for i in b
                )
                self.assertLessEqual(len(b) * max_eff, max_tokens)

        # Reject PVVSHD01 shards fail-closed
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _write_synthetic_v1_shard(root, "shard_v1_000.pvvshd", [0, 1])
            (root / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD01", "format_version": PVVSHD_VERSION, "hub_cap": {}, "shards": [entry]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "PVVSHD02"):
                scan_v2_corpus_metadata(root, tower_kind=IndependentTowerKind.STRUCT_3D)

    def test_eval_disjoint_dev_v2_single_paired_and_fail_closed_pairing(self) -> None:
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
            dev_root = _build_pvvshd02_only_dev_dir(root / "dev")

            torch.manual_seed(21)
            s_cfg = Struct3dTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, partner_k_neighbors=4)
            e_cfg = EvoTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8)
            s_model = Struct3dTowerV2(s_cfg)
            e_model = EvoTowerV2(e_cfg)

            s_ckpt = root / "s3d_best.pt"
            e_ckpt = root / "evo_best.pt"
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

            # Fail-closed pairing checks
            with self.assertRaisesRegex(ValueError, "pvvep02_struct3d"):
                evaluate_disjoint_dev(dev_dir=dev_root, checkpoint_path=e_ckpt, evo_checkpoint_path=e_ckpt, device="cpu")
            with self.assertRaisesRegex(ValueError, "pvvep02_evo"):
                evaluate_disjoint_dev(dev_dir=dev_root, checkpoint_path=s_ckpt, evo_checkpoint_path=s_ckpt, device="cpu")

            # Single-tower Struct3dTowerV2 alone (zero fabrication + empty CSV cols)
            csv_3d = root / "preds_3d.csv"
            rep_3d = evaluate_disjoint_dev(dev_dir=dev_root, checkpoint_path=s_ckpt, device="cpu", out_preds_csv=csv_3d)
            self.assertEqual(rep_3d["pvvshd_subdir"], "pvvshd02")
            self.assertEqual(rep_3d["evaluated_regimes"], ["3d_only"])
            self.assertTrue(rep_3d["single_tower_mode"])
            self.assertEqual(list(rep_3d["regimes"].keys()), ["3d_only"])
            self.assertIsNone(rep_3d["v12_gate"]["core_passed"])
            self.assertFalse(rep_3d["v12_gate"]["full_promotion_passed"])
            self.assertEqual(rep_3d["v12_gate"]["checks"]["s669_all_dual_beats_3d"]["status"], "skipped_single_tower")
            with csv_3d.open(encoding="utf-8") as fh:
                rows_3d = list(csv.DictReader(fh))
            self.assertEqual(len(rows_3d), 8)
            for row in rows_3d:
                self.assertEqual(row["delta_e_3d_plus_msa"], "")
                self.assertNotEqual(row["delta_e_3d_only"], "")
                self.assertEqual(row["delta_e_msa_only"], "")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _print_summary_table(rep_3d)
            self.assertIn("3d_only", buf.getvalue())
            self.assertNotIn("3d_plus_msa", buf.getvalue())

            # Single-tower EvoTowerV2 alone
            csv_evo = root / "preds_evo.csv"
            rep_evo = evaluate_disjoint_dev(dev_dir=dev_root, checkpoint_path=e_ckpt, device="cpu", out_preds_csv=csv_evo)
            self.assertEqual(rep_evo["evaluated_regimes"], ["msa_only"])
            self.assertTrue(rep_evo["single_tower_mode"])
            self.assertEqual(list(rep_evo["regimes"].keys()), ["msa_only"])
            with csv_evo.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self.assertEqual(row["delta_e_3d_plus_msa"], "")
                    self.assertEqual(row["delta_e_3d_only"], "")
                    self.assertNotEqual(row["delta_e_msa_only"], "")

            # Paired late fusion (`pvvep02_struct3d` + `--evo-checkpoint pvvep02_evo`)
            csv_pair = root / "preds_pair.csv"
            rep_pair = evaluate_disjoint_dev(
                dev_dir=dev_root,
                checkpoint_path=s_ckpt,
                evo_checkpoint_path=e_ckpt,
                fusion_weight=0.75,
                device="cpu",
                out_preds_csv=csv_pair,
            )
            self.assertEqual(rep_pair["evaluated_regimes"], ["3d_plus_msa", "3d_only", "msa_only"])
            self.assertFalse(rep_pair["single_tower_mode"])
            self.assertEqual(set(rep_pair["regimes"].keys()), {"3d_plus_msa", "3d_only", "msa_only"})
            self.assertEqual(
                rep_pair["regimes"]["3d_only"]["s669"]["all"]["spearman_pooled"],
                rep_3d["regimes"]["3d_only"]["s669"]["all"]["spearman_pooled"],
            )
            self.assertEqual(
                rep_pair["regimes"]["msa_only"]["s669"]["all"]["spearman_pooled"],
                rep_evo["regimes"]["msa_only"]["s669"]["all"]["spearman_pooled"],
            )
            with csv_pair.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self.assertNotEqual(row["delta_e_3d_plus_msa"], "")
                    self.assertNotEqual(row["delta_e_3d_only"], "")
                    self.assertNotEqual(row["delta_e_msa_only"], "")

    def test_end_to_end_smoke_train_resume_sigterm_and_dev_error_isolation(self) -> None:
        import torch

        from vep_train.features import TokenBatchConfig
        from vep_train.model_v2 import (
            EvoTowerV2Config,
            IndependentTowerKind,
            Struct3dTowerV2Config,
        )
        from vep_train.train_v2 import (
            V2TrainConfig,
            run_v2_smoke_step,
            train_v2_model,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_shards = root / "train_shards"
            train_shards.mkdir()
            # Ensure both train folds (0, 2) and val fold (1) have both 3D and MSA records
            def _make_bimodal_all(d: dict) -> None:
                pass

            # Build 2 shards: fold [0, 0, 0] and fold [1, 1, 1] so train & val both have 3D + MSA!
            from vep_train.tests.test_pvvshd02 import _write_synthetic_v2_shard

            e0 = _write_synthetic_v2_shard(train_shards, "shard_v2_000.pvvshd", fold_ids=[0, 0, 0], shard_index=0)
            e1 = _write_synthetic_v2_shard(train_shards, "shard_v2_001.pvvshd", fold_ids=[1, 1, 1], shard_index=1)
            (train_shards / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD02", "format_version": 2, "hub_cap": {}, "shards": [e0, e1]}),
                encoding="utf-8",
            )
            dev_root = _build_pvvshd02_only_dev_dir(root / "dev")
            device = torch.device("cpu")

            for tower_kind in (IndependentTowerKind.STRUCT_3D, IndependentTowerKind.EVO_MSA):
                m_cfg = (
                    Struct3dTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, partner_k_neighbors=4)
                    if tower_kind is IndependentTowerKind.STRUCT_3D
                    else EvoTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8)
                )
                t_cfg = V2TrainConfig(
                    tower_kind=tower_kind,
                    val_fold=1,
                    epochs=2,
                    lr=1.0e-3,
                    lr_min=1.0e-4,
                    warmup_steps=1,
                    ema_decay=0.9,
                    amp="none",
                    num_workers=0,
                    eval_every=1,
                    dev_eval_epochs=(1, 2),
                    batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
                )

                # 1. --smoke-step passes cleanly
                smoke = run_v2_smoke_step(shards_dir=train_shards, model_cfg=m_cfg, train_cfg=t_cfg, device=device)
                self.assertTrue(smoke["step_finite"])
                self.assertEqual(smoke["tower_kind"], tower_kind.value)

                # 2. 2-epoch train with preloaded dev panel -> last.pt, best.pt, metrics.jsonl, eval_best.json
                out_dir = root / f"run_{tower_kind.value}"
                res = train_v2_model(
                    shards_dir=train_shards,
                    out_dir=out_dir,
                    model_cfg=m_cfg,
                    train_cfg=t_cfg,
                    device=device,
                    dev_dir=dev_root,
                )
                self.assertEqual(res["epochs_completed"], 2)
                self.assertTrue(res["eval_best_finalized"])
                self.assertTrue((out_dir / "last.pt").is_file())
                self.assertTrue((out_dir / "best.pt").is_file())
                self.assertTrue((out_dir / "eval_best.json").is_file())
                rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(rows), 2)
                self.assertIsNotNone(rows[0]["eval"]["val_logit_rms"])
                self.assertIsNotNone(rows[0]["eval"]["val_wt_rec"])
                self.assertIsNotNone(rows[0]["eval"]["val_wt_ppl"])
                self.assertIsNotNone(rows[0]["dev_eval"])
                self.assertIsNone(rows[0]["dev_eval_error"])
                if tower_kind is IndependentTowerKind.EVO_MSA:
                    self.assertIsNotNone(rows[0]["eval"]["val_masked_msa_probe_kl"])

                # 3. --resume to epoch 3 + fail-closed resume mismatch
                t_cfg_3 = V2TrainConfig(
                    tower_kind=tower_kind,
                    val_fold=1,
                    epochs=3,
                    lr=1.0e-3,
                    lr_min=1.0e-4,
                    warmup_steps=1,
                    ema_decay=0.9,
                    amp="none",
                    num_workers=0,
                    eval_every=1,
                    dev_eval_epochs=(3,),
                    batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
                )
                res3 = train_v2_model(
                    shards_dir=train_shards,
                    out_dir=out_dir,
                    model_cfg=m_cfg,
                    train_cfg=t_cfg_3,
                    device=device,
                    dev_dir=dev_root,
                    resume_path=out_dir / "last.pt",
                )
                self.assertEqual(res3["epochs_completed"], 3)

                bad_fold_cfg = V2TrainConfig(
                    tower_kind=tower_kind,
                    val_fold=2,
                    epochs=3,
                    amp="none",
                    num_workers=0,
                )
                with self.assertRaisesRegex(ValueError, "val_fold"):
                    train_v2_model(
                        shards_dir=train_shards,
                        out_dir=out_dir,
                        model_cfg=m_cfg,
                        train_cfg=bad_fold_cfg,
                        device=device,
                        resume_path=out_dir / "last.pt",
                    )

            # 4. Non-fatal dev_eval failure isolation (checkpoints saved BEFORE dev_eval!)
            out_err = root / "run_dev_err"
            s_cfg = Struct3dTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, partner_k_neighbors=4)
            t_err = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=1,
                amp="none",
                num_workers=0,
                eval_every=1,
                dev_eval_epochs=(1,),
                batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
            )
            with mock.patch("vep_train.train_v2.evaluate_preloaded_v2_dev_panel", side_effect=RuntimeError("boom-dev")):
                res_err = train_v2_model(
                    shards_dir=train_shards,
                    out_dir=out_err,
                    model_cfg=s_cfg,
                    train_cfg=t_err,
                    device=device,
                    dev_dir=dev_root,
                )
            self.assertTrue((out_err / "last.pt").is_file())
            self.assertTrue((out_err / "best.pt").is_file())
            err_rows = [json.loads(ln) for ln in (out_err / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertIn("boom-dev", str(err_rows[0]["dev_eval_error"]))
            self.assertEqual(res_err["epochs_completed"], 1)

            # 5. SIGTERM graceful exit: finishes epoch 1, saves last.pt, skips eval_best.json
            out_sig = root / "run_sigterm"
            t_sig = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=3,
                amp="none",
                num_workers=0,
                eval_every=1,
                dev_eval_epochs=(),
                batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
            )
            orig_eval = __import__("vep_train.train_v2", fromlist=["evaluate_v2_tower_validation"]).evaluate_v2_tower_validation

            def _eval_and_sigterm(*args, **kwargs):
                os.kill(os.getpid(), signal.SIGTERM)
                return orig_eval(*args, **kwargs)

            with mock.patch("vep_train.train_v2.evaluate_v2_tower_validation", side_effect=_eval_and_sigterm):
                res_sig = train_v2_model(
                    shards_dir=train_shards,
                    out_dir=out_sig,
                    model_cfg=s_cfg,
                    train_cfg=t_sig,
                    device=device,
                )
            self.assertTrue(res_sig["stopped_by_sigterm"])
            self.assertEqual(res_sig["epochs_completed"], 1)
            self.assertTrue((out_sig / "last.pt").is_file())
            self.assertFalse((out_sig / "eval_best.json").exists())
            self.assertFalse(res_sig["eval_best_finalized"])

    def test_real_pvvshd02_disjoint_dev_panel_if_present(self) -> None:
        dev_dir_env = os.environ.get("PVAULT_DISJOINT_DEV_DIR", "").strip()
        if not dev_dir_env:
            self.skipTest("Set PVAULT_DISJOINT_DEV_DIR to run real pvvshd02 dev panel check")
        dev_dir = Path(dev_dir_env)
        if not (dev_dir / "pvvshd02" / "manifest.json").is_file():
            self.skipTest("Real pvvshd02 dev shards not present in PVAULT_DISJOINT_DEV_DIR")

        import torch

        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            IndependentTowerKind,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
            score_independent_v2_late_fusion,
        )
        from vep_train.train_v2 import evaluate_preloaded_v2_dev_panel, preload_v2_dev_panel

        device = torch.device("cpu")
        s_cfg = Struct3dTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, partner_k_neighbors=4)
        e_cfg = EvoTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8)

        panel_3d = preload_v2_dev_panel(dev_dir, tower_kind=IndependentTowerKind.STRUCT_3D, model_cfg=s_cfg)
        panel_evo = preload_v2_dev_panel(dev_dir, tower_kind=IndependentTowerKind.EVO_MSA, model_cfg=e_cfg)
        self.assertGreaterEqual(len(panel_3d.samples), 90)
        self.assertEqual(len(panel_3d.samples), len(panel_evo.samples))
        # Verify real BioAssembly 1 partner chains are loaded on oligomeric dev proteins
        self.assertTrue(any(s.partner_len > 0 for s in panel_3d.samples))

        # Run a quick subset of 4 proteins through both towers to keep CPU test runtime < 2s
        sub_3d = panel_3d.samples[:4]
        sub_evo = panel_evo.samples[:4]
        from vep_train.model_v2 import score_evo_v2_samples_with_rms, score_struct3d_v2_samples_with_rms

        s_model = Struct3dTowerV2(s_cfg)
        e_model = EvoTowerV2(e_cfg)
        sm3, sig3 = score_struct3d_v2_samples_with_rms(s_model, device, list(sub_3d), max_tokens=4096)  # type: ignore[arg-type]
        sme, sige = score_evo_v2_samples_with_rms(e_model, device, list(sub_evo), max_tokens=4096)  # type: ignore[arg-type]
        for s3 in sub_3d:
            acc = s3.accession
            de_fused = score_independent_v2_late_fusion(
                sm3[acc][0], sig3[acc], sme[acc][0], sige[acc], s3.n_eff_full, s3.has_msa
            )
            self.assertTrue(bool(np.all(np.isfinite(de_fused))))
            self.assertGreater(sig3[acc], 0.0)
            self.assertGreater(sige[acc], 0.0)

        # Also check evaluate_preloaded_v2_dev_panel API works cleanly on a 2-protein subset
        tiny_panel = type(panel_3d)(
            tower_kind=panel_3d.tower_kind,
            regime_name=panel_3d.regime_name,
            dataset=panel_3d.dataset,
            samples=sub_3d,
            s669_slices={k: v & {s.accession for s in sub_3d} for k, v in panel_3d.s669_slices.items()},
            clinvar_slices={k: v & {s.accession for s in sub_3d} for k, v in panel_3d.clinvar_slices.items()},
        )
        rep = evaluate_preloaded_v2_dev_panel(s_model, tiny_panel, device=device, max_tokens=4096)
        self.assertEqual(rep["num_proteins"], 4)
        self.assertIsNotNone(rep["logit_rms_mean"])

    def test_unconditional_blas_pin_and_symint_and_non_ema_resume(self) -> None:
        import inspect
        import torch

        from vep_train.model_v2 import (
            DualMaskEdgeGatedMpnnLayer,
            IndependentTowerKind,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
        )
        from vep_train.features import TokenBatchConfig
        from vep_train.tests.test_pvvshd02 import _write_synthetic_v2_shard
        from vep_train.train_v2 import (
            V2TrainConfig,
            _BLAS_SINGLE_THREAD_ENV_KEYS,
            _pin_single_thread_blas_env,
            train_v2_model,
        )

        # 1. Unconditional BLAS/OMP env pin overrides pre-existing host/container values > 1
        saved = {k: os.environ.get(k) for k in _BLAS_SINGLE_THREAD_ENV_KEYS}
        try:
            for k in _BLAS_SINGLE_THREAD_ENV_KEYS:
                os.environ[k] = "32"
            _pin_single_thread_blas_env()
            for k in _BLAS_SINGLE_THREAD_ENV_KEYS:
                self.assertEqual(os.environ[k], "1")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # 2. Struct3dTowerV2 forward / encode_backbone / DualMaskEdgeGatedMpnnLayer must never coerce dynamic shapes with int()
        for fn in (
            DualMaskEdgeGatedMpnnLayer.forward_dual_mask,
            Struct3dTowerV2.encode_backbone,
            Struct3dTowerV2.forward,
        ):
            src = inspect.getsource(fn)
            self.assertNotIn("int(h.shape", src)
            self.assertNotIn("int(e.shape", src)
            self.assertNotIn("int(nbr_idx.shape", src)
            self.assertNotIn("int(base_node_feat.shape", src)

        # 3. Resuming a non-EMA checkpoint (--ema-decay 0.0) into an EMA-enabled run initializes EMA from restored weights
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_shards = root / "train_shards"
            train_shards.mkdir()
            e0 = _write_synthetic_v2_shard(train_shards, "shard_v2_000.pvvshd", fold_ids=[0, 0, 0], shard_index=0)
            e1 = _write_synthetic_v2_shard(train_shards, "shard_v2_001.pvvshd", fold_ids=[1, 1, 1], shard_index=1)
            (train_shards / "manifest.json").write_text(
                json.dumps({"format_magic": "PVVSHD02", "format_version": 2, "hub_cap": {}, "shards": [e0, e1]}),
                encoding="utf-8",
            )
            out_dir = root / "non_ema_resume"
            s_cfg = Struct3dTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, partner_k_neighbors=4)

            t_no_ema = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=1,
                lr=1e-3,
                warmup_steps=1,
                ema_decay=0.0,
                num_workers=0,
                seed=77,
                eval_every=1,
                dev_eval_epochs=(),
                batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
            )
            train_v2_model(
                shards_dir=train_shards,
                out_dir=out_dir,
                model_cfg=s_cfg,
                train_cfg=t_no_ema,
                device=device,
            )
            ckpt_ep1 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertIsNone(ckpt_ep1.get("ema_meta"))
            self.assertIsNone(ckpt_ep1.get("ema_state_dict"))

            # Resume into EMA-enabled run with lr=0.0 so model weights stay pinned; EMA must match ckpt_ep1 weights!
            t_with_ema = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                epochs=2,
                lr=1e-9,
                lr_min=1e-9,
                warmup_steps=0,
                ema_decay=0.9999,
                num_workers=0,
                seed=999,  # Different seed ensures fresh random init would differ hugely!
                eval_every=1,
                dev_eval_epochs=(),
                batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
            )
            train_v2_model(
                shards_dir=train_shards,
                out_dir=out_dir,
                model_cfg=s_cfg,
                train_cfg=t_with_ema,
                device=device,
                resume_path=out_dir / "last.pt",
            )
            ckpt_ep2 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertIsNotNone(ckpt_ep2.get("ema_state_dict"))
            raw_ep1 = ckpt_ep1["model_state_dict"]
            ema_ep2 = ckpt_ep2["ema_state_dict"]
            max_diff = max(
                float((raw_ep1[k].float() - ema_ep2[k].float()).abs().max().item())
                for k in raw_ep1
                if k in ema_ep2
            )
            self.assertLess(max_diff, 1e-3, f"EMA shadow was not seeded from restored non-EMA weights (max_diff={max_diff})")

    def test_zero_param_per_residue_convex_fusion_invariants(self) -> None:
        from vep_train.constants import StructureModality
        from vep_train.model_v2 import (
            V2FusionMode,
            compute_v2_per_residue_fusion_weights,
            score_independent_v2_late_fusion,
        )

        # 1. Experimental crystal structure ignores negative/z-scored B-factors in coord_qual_f16
        cm = np.array([1, 1, 0, 1], dtype=np.uint8)
        b_factors = np.array([-2.0, -0.5, 0.0, 5.0], dtype=np.float16)
        gaps = np.array([0.0, 0.9, 0.0, 1.0], dtype=np.float32)
        a_exp, b_exp = compute_v2_per_residue_fusion_weights(
            cm, b_factors, int(StructureModality.EXPERIMENTAL), gaps, n_eff_full=100.0, has_msa=True, fusion_weight=1.0
        )
        np.testing.assert_allclose(a_exp + b_exp, np.ones(4, dtype=np.float32), atol=1e-6)
        self.assertGreater(float(a_exp[0]), 0.5)  # 1.0 / (1.0 + 100/108)
        self.assertGreater(float(a_exp[1]), float(a_exp[0]))  # gappy col trusts 3D more
        self.assertAlmostEqual(float(a_exp[2]), 0.0, places=6)  # missing coord_mask -> 100% Evo
        self.assertAlmostEqual(float(b_exp[2]), 1.0, places=6)
        self.assertAlmostEqual(float(a_exp[3]), 1.0, places=6)  # 100% gap col -> 100% 3D
        self.assertAlmostEqual(float(b_exp[3]), 0.0, places=6)

        # 2. AlphaFold structure scales 3D confidence linearly by pLDDT / 100.0
        plddt = np.array([95.0, 30.0, 90.0, 50.0], dtype=np.float16)
        a_af, b_af = compute_v2_per_residue_fusion_weights(
            cm, plddt, int(StructureModality.ALPHAFOLD), np.zeros(4, dtype=np.float32), n_eff_full=100.0, has_msa=True, fusion_weight=1.0
        )
        np.testing.assert_allclose(a_af + b_af, np.ones(4, dtype=np.float32), atol=1e-6)
        self.assertGreater(float(a_af[0]), float(a_af[1]))  # high pLDDT trusts 3D more than low pLDDT loop
        self.assertGreater(float(b_af[1]), float(b_af[0]))  # low pLDDT loop shifts weight to Evo

        # 3. Exact orphan fallback even if delta_e_evo is NaN
        a_orp, b_orp = compute_v2_per_residue_fusion_weights(
            cm, plddt, int(StructureModality.ALPHAFOLD), gaps, n_eff_full=0.0, has_msa=False, fusion_weight=1.0
        )
        np.testing.assert_array_equal(a_orp, np.ones(4, dtype=np.float32))
        np.testing.assert_array_equal(b_orp, np.zeros(4, dtype=np.float32))
        de3 = np.ones((4, 20), dtype=np.float32) * 2.0
        de_nan = np.full((4, 20), np.nan, dtype=np.float32)
        fused_orp = score_independent_v2_late_fusion(
            de3, 2.0, de_nan, 1.5, n_eff_full=0.0, has_msa=False,
            fusion_mode=V2FusionMode.PER_RESIDUE_CONVEX, alpha_3d=a_orp, beta_evo=b_orp,
        )
        np.testing.assert_allclose(fused_orp, np.ones((4, 20), dtype=np.float32), atol=1e-6)

        # 4. Exact convex blend output matches alpha * (de3/s3) + beta * (dee/se)
        dee = np.ones((4, 20), dtype=np.float32) * -3.0
        fused = score_independent_v2_late_fusion(
            de3, 2.0, dee, 3.0, n_eff_full=100.0, has_msa=True, fusion_weight=1.0,
            fusion_mode=V2FusionMode.PER_RESIDUE_CONVEX, alpha_3d=a_af, beta_evo=b_af,
        )
        expected = a_af[:, None] * 1.0 + b_af[:, None] * (-1.0)
        np.testing.assert_allclose(fused, np.broadcast_to(expected, (4, 20)), atol=1e-6)

    def test_evo_pssm_skip_anticopy_gauge_grad_and_snapshot(self) -> None:
        import torch

        from vep_train.dataset import PvvshdCorpus
        from vep_train.eval_disjoint_dev import _load_pytorch_checkpoint_model
        from vep_train.features import ModalityDropoutConfig, make_sample_rng
        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            IndependentTowerKind,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
            V2LossWeights,
            build_evo_v2_sample_numpy,
            collate_evo_v2_batch,
            compute_v2_tower_losses,
            count_v2_parameters,
        )
        from vep_train.train_v2 import TokenBatchConfig, V2TrainConfig, train_v2_model

        # 1. Backward-compatible config deserialization + exact +132 param / L3 cache check
        legacy_dict = EvoTowerV2Config().to_dict()
        legacy_dict.pop("use_pssm_skip", None)
        legacy_cfg = EvoTowerV2Config.from_dict(legacy_dict)
        self.assertFalse(legacy_cfg.use_pssm_skip)

        base_evo = EvoTowerV2(EvoTowerV2Config(use_pssm_skip=False))
        skip_evo = EvoTowerV2(EvoTowerV2Config(use_pssm_skip=True))
        base_cnt = count_v2_parameters(base_evo)
        skip_cnt = count_v2_parameters(skip_evo)
        self.assertEqual(skip_cnt["inference_params"] - base_cnt["inference_params"], 132)
        s3d_cnt = count_v2_parameters(Struct3dTowerV2(Struct3dTowerV2Config()))
        self.assertLessEqual(s3d_cnt["inference_mib_fp32"] + skip_cnt["inference_mib_fp32"], 16.0)

        # 2. Strict INV-V2-ANTI-COPY-3 masked-column zeroing + zero-sum gauge + gradient flow
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_root = _build_pvvshd02_only_dev_dir(root, fold_ids=[0, 1, 0, 1])
            train_shards = dev_root / "pvvshd02"
            corpus = PvvshdCorpus(train_shards)
            try:
                samples = [
                    build_evo_v2_sample_numpy(
                        corpus[i],
                        is_training=True,
                        model_cfg=EvoTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, use_pssm_skip=True),
                        dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.50, shallow_shell_drop_prob=0.50),
                        rng=make_sample_rng(999, 0, i),
                    )
                    for i in range(len(corpus))
                ]
            finally:
                corpus.close()
            batch = collate_evo_v2_batch(samples)
            # Populate shell 1 with a distinct profile on active unmasked columns to verify multi-shell blend grads
            sh_act = (batch["node_feat"][..., 71] > 0.5) & (batch["node_feat"][..., 60] > 0.5)
            self.assertTrue(sh_act.any().item())
            batch["node_feat"][sh_act, 20:40] = torch.roll(batch["node_feat"][sh_act, 0:20], shifts=3, dims=-1)
            batch["node_feat"][sh_act, 61] = 1.0
            small_cfg = EvoTowerV2Config.for_hidden_dim(16, num_layers=1, k_neighbors=8, use_pssm_skip=True)
            model = EvoTowerV2(small_cfg)
            skip_logits = model._compute_pssm_skip_logits(batch["node_feat"], batch["res_mask"])
            self.assertTrue(torch.isfinite(skip_logits).all().item())
            # Exact zero on every masked or padded residue (zero input-copy shortcut!)
            masked_or_pad = batch["msa_col_masked"] | (~batch["res_mask"])
            self.assertTrue(masked_or_pad.any().item())
            self.assertEqual(float(skip_logits[masked_or_pad].abs().max().item()), 0.0)
            # Non-zero & zero-mean on active unmasked columns
            active_cols = batch["res_mask"] & (batch["node_feat"][..., 71] > 0.5) & (batch["node_feat"][..., 60:63].max(dim=-1).values > 0.5)
            self.assertTrue(active_cols.any().item())
            self.assertGreater(float(skip_logits[active_cols].abs().max().item()), 0.0)
            self.assertLess(float(skip_logits[active_cols].mean(dim=-1).abs().max().item()), 1e-5)

            out = model(batch)
            self.assertLess(float(out.h_i[batch["res_mask"]].sum(dim=-1).abs().max().item()), 1e-4)
            lw = V2LossWeights.for_tower(IndependentTowerKind.EVO_MSA)
            loss_bd = compute_v2_tower_losses(out, batch, lw, tower_kind=IndependentTowerKind.EVO_MSA)
            loss_bd.total.backward()
            for p_name in ("pssm_shell_logits", "pssm_gate_fc1.weight", "pssm_gate_fc2.weight"):
                param = dict(model.named_parameters())[p_name]
                self.assertIsNotNone(param.grad, f"Missing grad for {p_name}")
                self.assertTrue(torch.isfinite(param.grad).all().item())
                self.assertGreater(float(param.grad.abs().max().item()), 0.0, f"Zero grad for {p_name}")

            # 3. End-to-end snapshot saving & reload via eval_disjoint_dev loader
            out_dir = root / "run_skip_snap"
            t_cfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.EVO_MSA,
                val_fold=1,
                epochs=2,
                amp="none",
                num_workers=0,
                eval_every=1,
                dev_eval_epochs=(),
                save_snapshot_epochs=(1,),
                batch=TokenBatchConfig(max_tokens=512, max_batch_size=4, eval_max_tokens=512),
            )
            train_v2_model(
                shards_dir=train_shards,
                out_dir=out_dir,
                model_cfg=small_cfg,
                train_cfg=t_cfg,
                device=torch.device("cpu"),
            )
            snap_path = out_dir / "epoch_001.pt"
            self.assertTrue(snap_path.is_file())
            loaded_model, _, loaded_meta = _load_pytorch_checkpoint_model(
                snap_path, use_raw_weights=False, device_str="cpu", amp_mode="none"
            )
            self.assertTrue(loaded_model.cfg.use_pssm_skip)
            self.assertEqual(loaded_meta["model_arch"], "pvvep02_evo")

    def test_evo_clade_skip_anticopy_gauge_grad_and_compat(self) -> None:
        import torch

        from vep_train.dataset import PvvshdCorpus
        from vep_train.features import ModalityDropoutConfig, make_sample_rng
        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            IndependentTowerKind,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
            V2LossWeights,
            build_evo_v2_sample_numpy,
            collate_evo_v2_batch,
            compute_v2_tower_losses,
            count_v2_parameters,
        )

        # 1. Backward compatibility + exact +146 param / L3 budget check
        legacy_dict = EvoTowerV2Config().to_dict()
        legacy_dict.pop("use_clade_skip", None)
        self.assertFalse(EvoTowerV2Config.from_dict(legacy_dict).use_clade_skip)

        base_cnt = count_v2_parameters(EvoTowerV2(EvoTowerV2Config(use_pssm_skip=True, use_clade_skip=False)))
        dual_cnt = count_v2_parameters(EvoTowerV2(EvoTowerV2Config(use_pssm_skip=True, use_clade_skip=True)))
        self.assertEqual(dual_cnt["inference_params"] - base_cnt["inference_params"], 146)
        s3d_cnt = count_v2_parameters(Struct3dTowerV2(Struct3dTowerV2Config()))
        self.assertLessEqual(s3d_cnt["inference_mib_fp32"] + dual_cnt["inference_mib_fp32"], 16.0)

        # 2. Exact masked/padded zeroing + zero-mean + gradient flow
        with tempfile.TemporaryDirectory() as tmp:
            dev_root = _build_pvvshd02_only_dev_dir(Path(tmp), fold_ids=[0, 1, 0, 1])
            corpus = PvvshdCorpus(dev_root / "pvvshd02")
            try:
                samples = [
                    build_evo_v2_sample_numpy(
                        corpus[i],
                        is_training=True,
                        model_cfg=EvoTowerV2Config.for_hidden_dim(
                            16, num_layers=1, k_neighbors=8, use_pssm_skip=True, use_clade_skip=True
                        ),
                        dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.50, shallow_shell_drop_prob=0.50),
                        rng=make_sample_rng(1001, 0, i),
                    )
                    for i in range(len(corpus))
                ]
            finally:
                corpus.close()
            batch = collate_evo_v2_batch(samples)
            # Populate distinct clade-jump & clade-depth channels on active unmasked residues only
            act = batch["res_mask"] & (batch["node_feat"][..., 71] > 0.5)
            self.assertTrue(act.any().item())
            ramp = torch.linspace(0.05, 0.95, 20, dtype=torch.float32)
            batch["node_feat"][act, 73:93] = ramp
            batch["node_feat"][act, 93:113] = ramp.flip(0)
            # Masked/padded must remain zero
            masked_or_pad = batch["msa_col_masked"] | (~batch["res_mask"])
            self.assertTrue(masked_or_pad.any().item())

            cfg = EvoTowerV2Config.for_hidden_dim(
                16, num_layers=1, k_neighbors=8, use_pssm_skip=True, use_clade_skip=True
            )
            model = EvoTowerV2(cfg)
            c_logits = model._compute_clade_skip_logits(batch["node_feat"], batch["res_mask"])
            self.assertTrue(torch.isfinite(c_logits).all().item())
            self.assertEqual(float(c_logits[masked_or_pad].abs().max().item()), 0.0)
            self.assertLess(float(c_logits[act].mean(dim=-1).abs().max().item()), 1e-5)

            out = model(batch)
            self.assertLess(float(out.h_i[batch["res_mask"]].sum(dim=-1).abs().max().item()), 1e-4)
            loss_bd = compute_v2_tower_losses(
                out, batch, V2LossWeights.for_tower(IndependentTowerKind.EVO_MSA), tower_kind=IndependentTowerKind.EVO_MSA
            )
            loss_bd.total.backward()
            for p_name in ("clade_gate_fc1.weight", "clade_gate_fc2.weight"):
                param = dict(model.named_parameters())[p_name]
                self.assertIsNotNone(param.grad, f"Missing grad for {p_name}")
                self.assertTrue(torch.isfinite(param.grad).all().item())
                self.assertGreater(float(param.grad.abs().max().item()), 0.0, f"Zero grad for {p_name}")

    def test_v21_blosum62_init_parity_and_depth_adaptive_pssm_smoothing(self) -> None:
        import math
        import re
        import torch

        from vep_train.constants import BLOSUM62_20X20_SCORES
        from vep_train.model_v2 import (
            EVO_V2_NODE_IN_DIM,
            EvoTowerV2,
            EvoTowerV2Config,
            Struct3dTowerV2,
            Struct3dTowerV2Config,
            count_v2_parameters,
        )

        # 1. Fail-closed config checks
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_pssm_skip=False, use_pssm_blosum=True)
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_pssm_skip=True, use_pssm_blosum=True, pssm_blosum_k=0.0)
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_pssm_skip=True, use_pssm_blosum=True, pssm_blosum_k=-4.0)
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_pssm_skip=True, use_pssm_blosum=True, pssm_blosum_k=float("nan"))
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_js_shrink=True, js_shrink_k=0.0)
        with self.assertRaises(ValueError):
            EvoTowerV2Config(use_js_shrink=True, js_shrink_k=float("inf"))

        # Backward-compatible config deserialization
        legacy_dict = EvoTowerV2Config(use_pssm_skip=True, use_clade_skip=True).to_dict()
        for k in ("use_pssm_blosum", "pssm_blosum_k", "use_js_shrink", "js_shrink_k"):
            legacy_dict.pop(k, None)
        restored = EvoTowerV2Config.from_dict(legacy_dict)
        self.assertFalse(restored.use_pssm_blosum)
        self.assertAlmostEqual(restored.pssm_blosum_k, 16.0)
        self.assertFalse(restored.use_js_shrink)
        self.assertAlmostEqual(restored.js_shrink_k, 64.0)

        # 2. Exact +400 param delta & <= 16.0 MiB combined L3 cache budget
        v20_cnt = count_v2_parameters(EvoTowerV2(EvoTowerV2Config(use_pssm_skip=True, use_clade_skip=True)))
        v21_model = EvoTowerV2(
            EvoTowerV2Config(use_pssm_skip=True, use_clade_skip=True, use_pssm_blosum=True, use_js_shrink=True)
        )
        v21_cnt = count_v2_parameters(v21_model)
        self.assertEqual(v21_cnt["inference_params"] - v20_cnt["inference_params"], 400)
        s3d_cnt = count_v2_parameters(Struct3dTowerV2(Struct3dTowerV2Config()))
        self.assertLessEqual(s3d_cnt["inference_mib_fp32"] + v21_cnt["inference_mib_fp32"], 16.0)

        # 3. Exact BLOSUM62_20X20_SCORES parity with pvault/crates/core/src/blosum.rs
        blosum_rs = Path(__file__).resolve().parents[3] / "crates" / "core" / "src" / "blosum.rs"
        if blosum_rs.is_file():
            src = blosum_rs.read_text(encoding="utf-8")
            m = re.search(r"pub const BLOSUM62_SCORES:\s*\[\[i8;\s*26\];\s*26\]\s*=\s*\[(.*?)\];", src, re.S)
            self.assertIsNotNone(m, "Failed to parse BLOSUM62_SCORES from blosum.rs")
            assert m is not None
            rows_raw = re.findall(r"\[([^\[\]]+)\]", m.group(1))
            self.assertEqual(len(rows_raw), 26)
            for r_idx in range(20):
                vals = [int(x.strip()) for x in rows_raw[r_idx].split(",") if x.strip()]
                self.assertEqual(tuple(vals[:20]), BLOSUM62_20X20_SCORES[r_idx], f"BLOSUM62 row {r_idx} mismatch")

        # Exact init logits == (ln(2) / 2) * BLOSUM62[a, b]
        assert v21_model.pssm_blosum_logits is not None
        expected_logits = torch.tensor(BLOSUM62_20X20_SCORES, dtype=torch.float32) * (math.log(2.0) / 2.0)
        torch.testing.assert_close(v21_model.pssm_blosum_logits.detach(), expected_logits, atol=1e-6, rtol=0.0)

        # 4. Low-N_eff vs high-N_eff BLOSUM62 smoothing behavior (W -> Y conservative vs W -> D radical)
        cfg_b = EvoTowerV2Config.for_hidden_dim(
            16, num_layers=1, k_neighbors=8, use_pssm_skip=True, use_pssm_blosum=True, pssm_blosum_k=16.0
        )
        cfg_no_b = EvoTowerV2Config.for_hidden_dim(
            16, num_layers=1, k_neighbors=8, use_pssm_skip=True, use_pssm_blosum=False
        )
        m_b = EvoTowerV2(cfg_b)
        m_no_b = EvoTowerV2(cfg_no_b)
        with torch.no_grad():
            assert m_b.pssm_gate_fc1 is not None and m_b.pssm_gate_fc2 is not None
            assert m_no_b.pssm_gate_fc1 is not None and m_no_b.pssm_gate_fc2 is not None
            m_b.pssm_gate_fc1.weight.zero_()
            m_b.pssm_gate_fc1.bias.zero_()
            m_b.pssm_gate_fc2.weight.zero_()
            m_b.pssm_gate_fc2.bias.zero_()  # gate == 2.0 * sigmoid(0) == 1.0 identically
            m_no_b.pssm_gate_fc1.weight.zero_()
            m_no_b.pssm_gate_fc1.bias.zero_()
            m_no_b.pssm_gate_fc2.weight.zero_()
            m_no_b.pssm_gate_fc2.bias.zero_()

        nf = torch.zeros((1, 3, EVO_V2_NODE_IN_DIM), dtype=torch.float32)
        res_mask = torch.tensor([[True, True, True]], dtype=torch.bool)
        # Site 0: pure W (index 18) at very shallow N_eff = 1.0
        nf[0, 0, 18] = 1.0
        nf[0, 0, 60] = 1.0
        nf[0, 0, 66] = math.log1p(1.0) / 6.0
        nf[0, 0, 71] = 1.0
        # Site 1: pure W (index 18) at very deep N_eff = expm1(12) ~= 162,754
        nf[0, 1, 18] = 1.0
        nf[0, 1, 60] = 1.0
        nf[0, 1, 66] = 2.0
        nf[0, 1, 71] = 1.0
        # Site 2: masked column (has_msa_col == 0)
        nf[0, 2, 18] = 1.0
        nf[0, 2, 60] = 1.0
        nf[0, 2, 66] = 1.0
        nf[0, 2, 71] = 0.0

        with torch.no_grad():
            out_b = m_b._compute_pssm_skip_logits(nf, res_mask)
            out_no_b = m_no_b._compute_pssm_skip_logits(nf, res_mask)
        # Masked column is strictly 0.0
        self.assertEqual(float(out_b[0, 2].abs().max().item()), 0.0)
        # Shallow N_eff = 1: BLOSUM62 strictly ranks W (18) > Y (19, conservative) > D (2, radical)
        self.assertGreater(float(out_b[0, 0, 18]), float(out_b[0, 0, 19]))
        self.assertGreater(float(out_b[0, 0, 19]), float(out_b[0, 0, 2]) + 0.5)
        # Without BLOSUM62, unseen Y and D receive identical flat pseudocount penalty!
        self.assertAlmostEqual(float(out_no_b[0, 0, 19]), float(out_no_b[0, 0, 2]), places=6)
        # Deep N_eff ~= 162k: lam ~= 1e-4, so BLOSUM-smoothed logits closely converge to raw profile
        self.assertLess(float((out_b[0, 1] - out_no_b[0, 1]).abs().max().item()), 0.15)
        # Zero-mean on active sites
        self.assertLess(float(out_b[0, :2].mean(dim=-1).abs().max().item()), 1e-5)

    def test_v21_js_shrink_residual_l2_and_armB_wt_kl_invariants(self) -> None:
        import math
        import torch

        from vep_train.dataset import PvvshdCorpus
        from vep_train.features import ModalityDropoutConfig, make_sample_rng
        from vep_train.model import potts_conditional_logits
        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            IndependentTowerKind,
            TowerV2Outputs,
            V2LossWeights,
            build_evo_v2_sample_numpy,
            collate_evo_v2_batch,
            compute_v2_tower_losses,
        )

        with tempfile.TemporaryDirectory() as tmp:
            dev_root = _build_pvvshd02_only_dev_dir(Path(tmp), fold_ids=[0, 1, 0, 1])
            corpus = PvvshdCorpus(dev_root / "pvvshd02")
            try:
                samples = [
                    build_evo_v2_sample_numpy(
                        corpus[i],
                        is_training=True,
                        model_cfg=EvoTowerV2Config.for_hidden_dim(
                            16,
                            num_layers=1,
                            k_neighbors=8,
                            use_pssm_skip=True,
                            use_pssm_blosum=True,
                            use_js_shrink=True,
                            use_clade_skip=True,
                        ),
                        dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.35, shallow_shell_drop_prob=0.0),
                        rng=make_sample_rng(2026, 0, i),
                    )
                    for i in range(2)
                ]
            finally:
                corpus.close()

            batch = collate_evo_v2_batch(samples)
            # Ensure sample 0 has known active-tier N_eff = 64.0 (s_j = 0.5 at k_j = 64.0)
            # and sample 1 is an orphan (has_msa_col = 0 everywhere -> neff_prot = 0 -> J_eff == 0).
            act0 = batch["res_mask"][0] & (batch["node_feat"][0, :, 71] > 0.5)
            self.assertTrue(act0.any().item())
            batch["node_feat"][0, act0, 66] = math.log1p(64.0) / 6.0
            ramp = torch.linspace(0.05, 0.95, 20, dtype=torch.float32)
            batch["node_feat"][0, act0, 73:93] = ramp
            batch["node_feat"][0, act0, 93:113] = ramp.flip(0)
            batch["node_feat"][1, :, 71] = 0.0
            batch["node_feat"][1, :, 66] = 0.0
            batch["is_superres_tier"].fill_(False)

            cfg = EvoTowerV2Config.for_hidden_dim(
                16,
                num_layers=1,
                k_neighbors=8,
                use_pssm_skip=True,
                use_pssm_blosum=True,
                pssm_blosum_k=16.0,
                use_js_shrink=True,
                js_shrink_k=64.0,
                use_clade_skip=True,
            )
            model = EvoTowerV2(cfg)
            out = model(batch)
            assert out.h_gnn is not None and out.h_skip is not None and out.j_ij_unshrunk is not None

            # 1. James-Stein shrinkage: s_j = 64 / (64 + 64) = 0.5 on sample 0; s_j = 0.0 on orphan sample 1
            torch.testing.assert_close(out.J_ij[0], 0.5 * out.j_ij_unshrunk[0], atol=1e-5, rtol=1e-5)
            self.assertEqual(float(out.J_ij[1].abs().max().item()), 0.0)
            self.assertGreater(float(out.j_ij_unshrunk[1].abs().max().item()), 0.0)
            # h_i == h_gnn + h_skip with both zero-mean
            torch.testing.assert_close(out.h_i, out.h_gnn + out.h_skip, atol=1e-5, rtol=1e-5)
            self.assertLess(float(out.h_gnn[batch["res_mask"]].mean(dim=-1).abs().max().item()), 1e-5)
            self.assertLess(float(out.h_skip[batch["res_mask"]].mean(dim=-1).abs().max().item()), 1e-5)

            skip_param_names = (
                "pssm_shell_logits",
                "pssm_gate_fc1.weight",
                "pssm_gate_fc2.weight",
                "pssm_blosum_logits",
                "clade_gate_fc1.weight",
                "clade_gate_fc2.weight",
            )

            # 2. Residual-only w_h_gnn_l2: gradients flow strictly to h_gnn (ZERO gradient to skips!)
            model.zero_grad(set_to_none=True)
            out = model(batch)
            lw_hgnn = V2LossWeights(
                w_potts_wt=0.0,
                wt_label_smoothing=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=0.0,
                w_indel_hmm=0.0,
                w_ins_aa=0.0,
                w_gauge_l2=0.0,
                w_h_l2=0.0,
                w_j_l2=0.0,
                w_h_gnn_l2=0.02,
                w_unmasked_wt_kl=0.0,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
            )
            bd_hgnn = compute_v2_tower_losses(out, batch, lw_hgnn, tower_kind=IndependentTowerKind.EVO_MSA)
            self.assertGreater(float(bd_hgnn.h_gnn_l2.item()), 0.0)
            bd_hgnn.total.backward()
            self.assertGreater(float(model.head_h.weight.grad.abs().max().item()), 0.0)
            params = dict(model.named_parameters())
            for p_name in skip_param_names:
                g = params[p_name].grad
                if g is not None:
                    self.assertEqual(float(g.abs().max().item()), 0.0, f"w_h_gnn_l2 leaked grad to {p_name}")

            # 3. Pre-shrink w_j_l2 penalizes raw j_ij_unshrunk even on orphan sample 1 (where J_ij == 0)
            batch_orphan = {k: (v[1:2].clone() if isinstance(v, torch.Tensor) else v[1:2]) for k, v in batch.items()}
            model.zero_grad(set_to_none=True)
            out_orp = model(batch_orphan)
            self.assertEqual(float(out_orp.J_ij.abs().max().item()), 0.0)
            lw_j = V2LossWeights(
                w_potts_wt=0.0,
                wt_label_smoothing=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=0.0,
                w_indel_hmm=0.0,
                w_ins_aa=0.0,
                w_gauge_l2=0.0,
                w_h_l2=0.0,
                w_j_l2=5.0e-3,
                w_h_gnn_l2=0.0,
                w_unmasked_wt_kl=0.0,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
            )
            bd_j = compute_v2_tower_losses(out_orp, batch_orphan, lw_j, tower_kind=IndependentTowerKind.EVO_MSA)
            self.assertGreater(float(bd_j.gauge_l2.item()), 0.0)
            bd_j.total.backward()
            self.assertGreater(float(model.head_j2.weight.grad.abs().max().item()), 0.0)

            # 4. Arm B w_unmasked_wt_kl: zero gradient to skips, non-zero grad to head_h & head_j2,
            #    strictly disjoint from anti_copy_mask, and exact KL == 0 at h_gnn + J_eff(wt) == 0.
            model.zero_grad(set_to_none=True)
            out = model(batch)
            lw_wtkl = V2LossWeights(
                w_potts_wt=0.0,
                wt_label_smoothing=0.0,
                w_homolog_nll=0.0,
                w_deep_msa_kl=0.0,
                w_indel_hmm=0.0,
                w_ins_aa=0.0,
                w_gauge_l2=0.0,
                w_h_l2=0.0,
                w_j_l2=0.0,
                w_h_gnn_l2=0.0,
                w_unmasked_wt_kl=0.25,
                w_aux_interface=0.0,
                w_aux_func_sites=0.0,
                w_aux_dynamics=0.0,
                w_aux_pvtopo=0.0,
                w_aux_phylo_rate=0.0,
            )
            bd_wtkl = compute_v2_tower_losses(out, batch, lw_wtkl, tower_kind=IndependentTowerKind.EVO_MSA)
            self.assertGreater(float(bd_wtkl.unmasked_wt_kl.item()), 0.0)
            bd_wtkl.total.backward()
            self.assertGreater(float(model.head_h.weight.grad.abs().max().item()), 0.0)
            self.assertGreater(float(model.head_j2.weight.grad.abs().max().item()), 0.0)
            for p_name in skip_param_names:
                g = params[p_name].grad
                if g is not None:
                    self.assertEqual(float(g.abs().max().item()), 0.0, f"w_unmasked_wt_kl leaked grad to {p_name}")

            # 4b. Disjoint from anti_copy_mask (masked cols + superres tier receive strictly zero gradient)
            h_gnn_leaf = out.h_gnn.detach().clone().requires_grad_(True)
            h_skip_leaf = out.h_skip.detach().clone().requires_grad_(True)
            j_leaf = out.J_ij.detach().clone().requires_grad_(True)
            syn_out = TowerV2Outputs(
                h_i=(h_gnn_leaf + h_skip_leaf),
                J_ij=j_leaf,
                indel_hmm_logits=out.indel_hmm_logits.detach(),
                ins_aa_logits=out.ins_aa_logits.detach(),
                aux={},
                h_gnn=h_gnn_leaf,
                h_skip=h_skip_leaf,
                j_ij_unshrunk=j_leaf,
            )
            bd_leaf = compute_v2_tower_losses(syn_out, batch, lw_wtkl, tower_kind=IndependentTowerKind.EVO_MSA)
            bd_leaf.total.backward()
            assert h_gnn_leaf.grad is not None and h_skip_leaf.grad is not None
            # Zero grad to h_skip everywhere
            self.assertEqual(float(h_skip_leaf.grad.abs().max().item()), 0.0)
            # Zero grad to h_gnn on masked columns (anti_copy_mask == True)
            masked_cols = batch["msa_col_masked"]
            self.assertTrue(masked_cols[0].any().item())
            self.assertEqual(float(h_gnn_leaf.grad[0, masked_cols[0]].abs().max().item()), 0.0)
            # Non-zero grad on unmasked active MSA columns
            unmasked_cols = batch["res_mask"][0] & (~batch["msa_col_masked"][0]) & ((batch["aux_site_flags"][0] & (1 << 10)) != 0)
            self.assertTrue(unmasked_cols.any().item())
            self.assertGreater(float(h_gnn_leaf.grad[0, unmasked_cols].abs().max().item()), 0.0)

            # Superres tier => anti_copy_mask all True => unmasked_wt_kl == 0.0
            batch_sr = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            batch_sr["is_superres_tier"].fill_(True)
            bd_sr = compute_v2_tower_losses(
                TowerV2Outputs(
                    h_i=out.h_i.detach(),
                    J_ij=out.J_ij.detach(),
                    indel_hmm_logits=out.indel_hmm_logits.detach(),
                    ins_aa_logits=out.ins_aa_logits.detach(),
                    aux={},
                    h_gnn=out.h_gnn.detach(),
                    h_skip=out.h_skip.detach(),
                    j_ij_unshrunk=out.j_ij_unshrunk.detach(),
                ),
                batch_sr,
                lw_wtkl,
                tower_kind=IndependentTowerKind.EVO_MSA,
            )
            self.assertEqual(float(bd_sr.unmasked_wt_kl.item()), 0.0)

            # 4c. Exact equilibrium: h_gnn = -J_eff(wt) => cond_wt_det_skip == h_skip => KL == 0.0
            j_wt_field = potts_conditional_logits(
                torch.zeros_like(out.h_gnn.detach()),
                out.J_ij.detach(),
                batch["nbr_idx"],
                batch["edge_mask"],
                batch["aa_u8"],
            )
            h_gnn_eq = -j_wt_field
            h_skip_eq = out.h_skip.detach()
            bd_eq = compute_v2_tower_losses(
                TowerV2Outputs(
                    h_i=h_gnn_eq + h_skip_eq,
                    J_ij=out.J_ij.detach(),
                    indel_hmm_logits=out.indel_hmm_logits.detach(),
                    ins_aa_logits=out.ins_aa_logits.detach(),
                    aux={},
                    h_gnn=h_gnn_eq,
                    h_skip=h_skip_eq,
                    j_ij_unshrunk=out.j_ij_unshrunk.detach(),
                ),
                batch,
                lw_wtkl,
                tower_kind=IndependentTowerKind.EVO_MSA,
            )
            self.assertLess(abs(float(bd_eq.unmasked_wt_kl.item())), 1e-6)

            # 5. Verify 0 TorchDynamo graph breaks on EvoTowerV2.1 forward (if torch.compile available)
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "explain"):
                explain_out = torch._dynamo.explain(model)(batch)
                self.assertEqual(
                    explain_out.graph_break_count,
                    0,
                    f"Unexpected TorchDynamo graph breaks in EvoTowerV2.1: {explain_out.break_reasons}",
                )

    def test_v21_c3d_gated_additive_fusion_uniformity_and_bounds(self) -> None:
        from vep_train.constants import StructureModality
        from vep_train.model_v2 import (
            V2FusionMode,
            compute_v2_c3d_gated_additive_fusion_weights,
            score_independent_v2_late_fusion,
        )

        # AlphaFold multi-domain protein with structured core (pLDDT=95), IDR tail (pLDDT=25), unmodeled (mask=0)
        cm = np.array([1, 1, 0, 1], dtype=np.uint8)
        plddt = np.array([95.0, 25.0, 80.0, 50.0], dtype=np.float16)
        a_af, b_af = compute_v2_c3d_gated_additive_fusion_weights(
            cm, plddt, int(StructureModality.ALPHAFOLD), n_eff_full=120.0, has_msa=True, fusion_weight=2.0, neff_ramp_k=8.0
        )
        g_p = 120.0 / 128.0
        denom = 1.0 + 2.0 * g_p
        exp_beta = (2.0 * g_p) / denom
        # beta_evo is strictly UNIFORM across every residue (zero PM-08 dilution!)
        np.testing.assert_allclose(b_af, np.full(4, exp_beta, dtype=np.float32), atol=1e-6)
        # alpha_3d mutes disordered low-pLDDT noise and zeroes unmodeled residues
        np.testing.assert_allclose(
            a_af,
            np.array([0.95 / denom, 0.25 / denom, 0.0, 0.50 / denom], dtype=np.float32),
            atol=1e-5,
        )
        # Cross-protein bound: alpha_3d[i] + beta_evo[i] <= 1.0 everywhere
        self.assertTrue(bool(np.all(a_af + b_af <= 1.0 + 1e-6)))

        # Experimental structure ignores B-factors -> c_3d == coord_mask
        bfac = np.array([-2.0, 4.5, 0.0, 1.0], dtype=np.float16)
        a_exp, b_exp = compute_v2_c3d_gated_additive_fusion_weights(
            cm, bfac, int(StructureModality.EXPERIMENTAL), n_eff_full=120.0, has_msa=True, fusion_weight=2.0, neff_ramp_k=8.0
        )
        np.testing.assert_allclose(b_exp, np.full(4, exp_beta, dtype=np.float32), atol=1e-6)
        np.testing.assert_allclose(
            a_exp, np.array([1.0 / denom, 1.0 / denom, 0.0, 1.0 / denom], dtype=np.float32), atol=1e-6
        )
        self.assertTrue(bool(np.all(a_exp + b_exp <= 1.0 + 1e-6)))

        # Exact orphan fallback (has_msa=False, n_eff_full=0, or w=0) ignores NaN delta_e_evo
        for args_orp in ((0.0, True, 2.0), (100.0, False, 2.0), (100.0, True, 0.0)):
            a_orp, b_orp = compute_v2_c3d_gated_additive_fusion_weights(
                cm, plddt, int(StructureModality.ALPHAFOLD), n_eff_full=args_orp[0], has_msa=args_orp[1], fusion_weight=args_orp[2]
            )
            np.testing.assert_array_equal(a_orp, np.ones(4, dtype=np.float32))
            np.testing.assert_array_equal(b_orp, np.zeros(4, dtype=np.float32))

        de3 = np.ones((4, 20), dtype=np.float32) * 2.0
        dee = np.ones((4, 20), dtype=np.float32) * -3.0
        de_nan = np.full((4, 20), np.nan, dtype=np.float32)
        fused_orp = score_independent_v2_late_fusion(
            de3, 2.0, de_nan, 1.5, n_eff_full=0.0, has_msa=False,
            fusion_mode=V2FusionMode.C3D_GATED_ADDITIVE, alpha_3d=a_orp, beta_evo=b_orp,
        )
        np.testing.assert_allclose(fused_orp, np.ones((4, 20), dtype=np.float32), atol=1e-6)

        fused = score_independent_v2_late_fusion(
            de3, 2.0, dee, 3.0, n_eff_full=120.0, has_msa=True, fusion_weight=2.0, neff_ramp_k=8.0,
            fusion_mode=V2FusionMode.C3D_GATED_ADDITIVE, alpha_3d=a_af, beta_evo=b_af,
        )
        expected = a_af[:, None] * 1.0 + b_af[:, None] * (-1.0)
        np.testing.assert_allclose(fused, np.broadcast_to(expected, (4, 20)), atol=1e-6)

    def test_v21_blosum_no_weight_decay_conf_rms_equal_homolog_weight_and_lru_cache(self) -> None:
        import torch

        from vep_train.export_pvvep import numpy_tower_rms_scale
        from vep_train.features import _compute_local_seq_candidates
        from vep_train.model_v2 import (
            EvoTowerV2,
            EvoTowerV2Config,
            IndependentTowerKind,
            TowerV2Outputs,
            V2LossWeights,
            compute_tower_rms_scale,
            compute_v2_tower_losses,
        )
        from vep_train.train import build_optimizer

        # 1. pssm_blosum_logits (2D) MUST be excluded from AdamW weight_decay
        cfg = EvoTowerV2Config.for_hidden_dim(
            16, num_layers=1, k_neighbors=8, use_pssm_skip=True, use_pssm_blosum=True, use_js_shrink=True
        )
        model = EvoTowerV2(cfg)
        opt = build_optimizer(model, lr=1.0e-3, weight_decay=1.0e-2, fused=False)
        assert model.pssm_blosum_logits is not None
        blosum_id = id(model.pssm_blosum_logits)
        head_h_id = id(model.head_h.weight)
        wd_by_id = {
            id(p): float(group["weight_decay"])
            for group in opt.param_groups
            for p in group["params"]
        }
        self.assertEqual(wd_by_id[blosum_id], 0.0, "pssm_blosum_logits must be in weight_decay == 0.0 group")
        self.assertAlmostEqual(wd_by_id[head_h_id], 1.0e-2, places=7)

        # 2. Confidence-weighted RMS scale invariance when appending a zero-c_3d disordered tail
        #    and exact PyTorch <-> NumPy parity (< 1e-4)
        torch.manual_seed(77)
        l_core, l_tail, k_e = 16, 48, 4
        l_full = l_core + l_tail
        h_core = torch.randn((l_core, 20), dtype=torch.float32) * 2.0
        h_core = h_core - h_core.mean(dim=-1, keepdim=True)
        j_core = torch.zeros((l_core, k_e, 20, 20), dtype=torch.float32)
        nbr_core = torch.zeros((l_core, k_e), dtype=torch.long)
        em_core = torch.zeros((l_core, k_e), dtype=torch.bool)
        wt_core = torch.arange(l_core, dtype=torch.long) % 20
        rm_core = torch.ones(l_core, dtype=torch.bool)
        w_core = torch.linspace(0.4, 0.95, l_core, dtype=torch.float32)

        # Append a 3x-longer disordered tail with near-zero signal and c_3d == 0.0
        h_tail = torch.randn((l_tail, 20), dtype=torch.float32) * 0.05
        h_tail = h_tail - h_tail.mean(dim=-1, keepdim=True)
        h_full = torch.cat([h_core, h_tail], dim=0)
        j_full = torch.zeros((l_full, k_e, 20, 20), dtype=torch.float32)
        nbr_full = torch.zeros((l_full, k_e), dtype=torch.long)
        em_full = torch.zeros((l_full, k_e), dtype=torch.bool)
        wt_full = torch.arange(l_full, dtype=torch.long) % 20
        rm_full = torch.ones(l_full, dtype=torch.bool)
        w_full = torch.cat([w_core, torch.zeros(l_tail, dtype=torch.float32)], dim=0)

        sig_core_w = float(compute_tower_rms_scale(h_core, j_core, nbr_core, em_core, wt_core, rm_core, site_weights=w_core).item())
        sig_full_w = float(compute_tower_rms_scale(h_full, j_full, nbr_full, em_full, wt_full, rm_full, site_weights=w_full).item())
        self.assertAlmostEqual(sig_core_w, sig_full_w, places=5)
        # Uniform RMS shrinks by ~sqrt(16/64) = 0.5x on the long disordered tail
        sig_core_u = float(compute_tower_rms_scale(h_core, j_core, nbr_core, em_core, wt_core, rm_core).item())
        sig_full_u = float(compute_tower_rms_scale(h_full, j_full, nbr_full, em_full, wt_full, rm_full).item())
        self.assertLess(sig_full_u, sig_core_u * 0.65)
        # Fallback to uniform when all site_weights == 0
        sig_zero_w = float(
            compute_tower_rms_scale(h_full, j_full, nbr_full, em_full, wt_full, rm_full, site_weights=torch.zeros_like(w_full)).item()
        )
        self.assertAlmostEqual(sig_zero_w, sig_full_u, places=6)
        # PyTorch <-> NumPy weighted RMS parity (< 1e-4)
        sig_np_w = numpy_tower_rms_scale(
            h_full.numpy(), j_full.numpy(), nbr_full.numpy(), em_full.numpy(), wt_full.numpy().astype(np.uint8),
            site_weights=w_full.numpy(),
        )
        self.assertLess(abs(sig_full_w - sig_np_w), 1.0e-5)

        # 3. Equal per-protein homolog-slot weighting: 1-homolog vs 8-homolog protein get identical grad magnitude
        bsz, seq_l, k_n, n_hom = 2, 12, 4, 8
        h_in = torch.zeros((bsz, seq_l, 20), dtype=torch.float32, requires_grad=True)
        j_in = torch.zeros((bsz, seq_l, k_n, 20, 20), dtype=torch.float32)
        nbr_b = torch.zeros((bsz, seq_l, k_n), dtype=torch.long)
        em_b = torch.zeros((bsz, seq_l, k_n), dtype=torch.bool)
        rev_b = torch.full((bsz, seq_l, k_n), -1, dtype=torch.long)
        aa_b = torch.zeros((bsz, seq_l), dtype=torch.long)
        hom_aa = torch.full((bsz, n_hom, seq_l), 3, dtype=torch.long)  # identical homolog sequence
        hom_valid = torch.zeros((bsz, n_hom), dtype=torch.bool)
        hom_valid[0, 0] = True  # protein 0: 1 valid homolog slot
        hom_valid[1, :] = True  # protein 1: 8 valid homolog slots
        syn_batch = {
            "res_mask": torch.ones((bsz, seq_l), dtype=torch.bool),
            "nbr_idx": nbr_b,
            "edge_mask": em_b,
            "rev_edge_slot": rev_b,
            "aa_u8": aa_b,
            "has_msa": torch.ones(bsz, dtype=torch.bool),
            "aux_flags": torch.zeros(bsz, dtype=torch.long),
            "aux_site_flags": torch.zeros((bsz, seq_l), dtype=torch.long),
            "homolog_aa_u8": hom_aa,
            "homolog_valid": hom_valid,
            "deep_aa_target": torch.zeros((bsz, seq_l, 20), dtype=torch.float32),
            "deep_msa_valid": torch.zeros((bsz, seq_l), dtype=torch.bool),
            "deep_t_jet": torch.zeros((bsz, seq_l), dtype=torch.float32),
            "indel_hmm_trans": torch.zeros((bsz, seq_l, 4), dtype=torch.float32),
            "indel_hmm_valid": torch.zeros((bsz, seq_l), dtype=torch.long),
            "indel_ins_aa_u8": torch.zeros((bsz, seq_l, 20), dtype=torch.long),
            "msa_col_masked": torch.zeros((bsz, seq_l), dtype=torch.bool),
            "is_superres_tier": torch.zeros(bsz, dtype=torch.bool),
        }
        lw_hom = V2LossWeights(
            w_potts_wt=0.0, wt_label_smoothing=0.0, w_homolog_nll=1.0, w_deep_msa_kl=0.0,
            w_indel_hmm=0.0, w_ins_aa=0.0, w_gauge_l2=0.0, w_h_l2=0.0, w_j_l2=0.0,
            w_h_gnn_l2=0.0, w_unmasked_wt_kl=0.0, tjet_loss_alpha=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0, w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        syn_out = TowerV2Outputs(
            h_i=h_in, J_ij=j_in,
            indel_hmm_logits=torch.zeros((bsz, seq_l, 4), dtype=torch.float32),
            ins_aa_logits=torch.zeros((bsz, seq_l, 20), dtype=torch.float32),
            aux={},
        )
        bd_hom = compute_v2_tower_losses(
            syn_out, syn_batch, lw_hom, tower_kind=IndependentTowerKind.EVO_MSA, active_homolog_slots=tuple(range(n_hom))
        )
        bd_hom.total.backward()
        assert h_in.grad is not None
        torch.testing.assert_close(h_in.grad[0], h_in.grad[1], atol=1e-6, rtol=1e-6)

        # 4. _compute_local_seq_candidates LRU cache returns immutable read-only arrays & hits cache
        _compute_local_seq_candidates.cache_clear()
        nbr1, val1 = _compute_local_seq_candidates(48, 32)
        nbr2, val2 = _compute_local_seq_candidates(48, 32)
        self.assertIs(nbr1, nbr2)
        self.assertIs(val1, val2)
        self.assertFalse(nbr1.flags.writeable)
        self.assertFalse(val1.flags.writeable)
        self.assertGreaterEqual(_compute_local_seq_candidates.cache_info().hits, 1)
        with self.assertRaises(ValueError):
            nbr1[0, 0] = 99


if __name__ == "__main__":
    unittest.main()
