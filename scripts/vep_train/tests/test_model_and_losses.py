# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & invariant tests for PVVEP01 features, dual-graph, model, losses, and crash-resume.

Zero-PyTorch tests run unconditionally with stdlib + numpy only; PyTorch model/loss/resume
tests auto-run whenever `torch` is available.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from vep_train.constants import (
    AuxPresenceFlags,
    ModalityRegime,
    MsaDepthTier,
    NUM_AA_CHANNELS,
    ResidueAuxBits,
    StructureModality,
    VepCorpusStratum,
)
from vep_train.dataset import PvvshdCorpus
from vep_train.features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    SampleIndexMeta,
    TokenBatchConfig,
    TokenBudgetBatchSampler,
    build_compact_sample_numpy,
    build_dual_graph_numpy,
    compute_geom_features_numpy,
    compute_reciprocal_edge_slots,
    make_sample_rng,
)
from vep_train.tests.test_dataset import _write_synthetic_shard

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def _make_helix_coords(seq_len: int, seed: int = 0) -> np.ndarray:
    """Generates clean non-degenerate synthetic 3D backbone coordinates [L, 12] (N, CA, C, O)."""
    rng = np.random.default_rng(seed)
    t = np.arange(seq_len, dtype=np.float32)
    # Alpha-helix-like backbone geometry (~1.5 A rise, ~2.3 A radius, ~100 deg/res)
    theta = t * np.float32(1.7453293)
    ca = np.stack([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * t], axis=-1)
    n = ca + np.array([-1.2, 0.4, -0.6], dtype=np.float32) + rng.normal(0.0, 0.05, size=ca.shape).astype(np.float32)
    c = ca + np.array([1.2, -0.3, 0.6], dtype=np.float32) + rng.normal(0.0, 0.05, size=ca.shape).astype(np.float32)
    o = c + np.array([0.4, 1.1, 0.2], dtype=np.float32) + rng.normal(0.0, 0.05, size=ca.shape).astype(np.float32)
    return np.concatenate([n, ca, c, o], axis=-1).astype(np.float32)


class TestFeaturesAndDualGraphNoTorch(unittest.TestCase):
    def test_zero_torch_top_level_imports(self) -> None:
        """Importing vep_train, dataset, features, verify_shards, export_pvvep MUST NOT import torch."""
        scripts_dir = str(Path(__file__).resolve().parents[2])
        code = (
            "import sys; "
            "import vep_train, vep_train.dataset, vep_train.features, "
            "vep_train.verify_shards, vep_train.export_pvvep, vep_train.eval_disjoint_dev; "
            "assert 'torch' not in sys.modules, f'Unexpected torch import: {sys.modules.get(\"torch\")}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": scripts_dir, "PATH": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")

    def test_dual_graph_regimes_involution_and_unmodeled_fallback(self) -> None:
        """INV-VEP-DUAL-GRAPH-1: 24+8, 32, 12+20, zero self-edges, exact rev_slot involution, unmodeled finiteness."""
        seq_len = 48
        coords = _make_helix_coords(seq_len).reshape(seq_len, 4, 3)
        ca = coords[:, 1, :]
        cmask = np.ones(seq_len, dtype=np.bool_)
        cmask[5:10] = False  # Unmodeled 3D loop!

        # Build synthetic APC-MI CSR with non-local edges
        from vep_train.dataset import ApcMiCsrView

        row_offs = [0]
        dsts: list[int] = []
        vals: list[float] = []
        for i in range(seq_len):
            for delta in (15, 20, 25, 30, 35):
                j = (i + delta) % seq_len
                if j != i:
                    dsts.append(j)
                    vals.append(0.5 + 0.01 * delta)
            row_offs.append(len(dsts))
        csr = ApcMiCsrView(
            row_offsets=np.array(row_offs, dtype=np.uint32),
            edge_dst=np.array(dsts, dtype=np.uint16),
            edge_val_f16=np.array(vals, dtype=np.float16),
            base_offset=0,
        )

        for regime in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY, ModalityRegime.MSA_ONLY):
            nbr, emask, h3d, rev, apc = build_dual_graph_numpy(
                seq_len=seq_len,
                regime=regime,
                ca_coords=ca if regime != ModalityRegime.MSA_ONLY else None,
                coord_mask=cmask if regime != ModalityRegime.MSA_ONLY else None,
                apc_csr=csr if regime != ModalityRegime.STRUCT_3D_ONLY else None,
                graph_cfg=DualGraphConfig(),
            )
            self.assertEqual(nbr.shape, (seq_len, 32))
            self.assertTrue(np.all(emask))
            # Zero self-edges & zero duplicate neighbors per row
            for i in range(seq_len):
                row = nbr[i, emask[i]].tolist()
                self.assertNotIn(i, row)
                self.assertEqual(len(row), len(set(row)))
            # Exact rev_edge_slot involution
            for i in range(seq_len):
                for s in range(32):
                    r = int(rev[i, s])
                    if r >= 0:
                        j = int(nbr[i, s])
                        self.assertEqual(int(nbr[j, r]), i)
                        self.assertEqual(int(rev[j, r]), s)
            # Unmodeled residues MUST have has_3d_edge == False
            self.assertFalse(np.any(h3d[5:10]))
            if regime == ModalityRegime.MSA_ONLY:
                self.assertFalse(np.any(h3d))
                # Verify APC-MI non-local edges were selected
                self.assertGreater(float(apc.sum()), 0.0)
            if regime == ModalityRegime.DUAL_3D_MSA:
                self.assertGreater(float(apc.sum()), 0.0)
                self.assertTrue(np.any(h3d))

            # Verify finite geometry even with unmodeled 3D residues containing NaN coordinates
            dirty_coords = coords.copy()
            dirty_coords[5:10] = np.nan
            tors, edge_in = compute_geom_features_numpy(
                dirty_coords, cmask if regime != ModalityRegime.MSA_ONLY else np.zeros(seq_len, dtype=np.bool_),
                nbr, emask, h3d, rev, apc,
            )
            self.assertTrue(np.all(np.isfinite(tors)))
            self.assertTrue(np.all(np.isfinite(edge_in)))

    def test_strict_padded_token_budget_sampler(self) -> None:
        metas = [
            SampleIndexMeta(0, i, seq_len=64 + (i * 37) % 900, stratum=int(VepCorpusStratum.PDB100), fold_id=0, has_3d=True, has_msa=True)
            for i in range(80)
        ]
        sampler = TokenBudgetBatchSampler(
            metas, max_tokens=2048, max_batch_size=16, max_effective_len=512, shuffle=True, seed=7
        )
        batches = sampler.build_batches()
        self.assertGreater(len(batches), 0)
        for batch in batches:
            self.assertLessEqual(len(batch), 16)
            l_max = max(min(metas[idx].seq_len, 512) for idx in batch)
            self.assertLessEqual(len(batch) * l_max, 2048)

    def test_availability_clamped_modality_dropout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _write_synthetic_shard(root, "shard_000.pvvshd", [0, 1])
            manifest = {"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with PvvshdCorpus(root) as corpus:
                s0 = corpus[0]
                # Simulate unimodal MSA-only sample by constructing a copy with coord=None
                from dataclasses import replace

                rec_no3d = s0.record.copy()
                rec_no3d["aux_flags"] = int(rec_no3d["aux_flags"]) & ~int(AuxPresenceFlags.HAS_3D_COORDS)
                s_msa_only = replace(s0, record=rec_no3d, coord_n_ca_c_o_f32=None, coord_mask_u8=None)
                for ep in range(20):
                    c = build_compact_sample_numpy(s_msa_only, is_training=True, rng=make_sample_rng(42, ep, 0))
                    self.assertEqual(c.regime, ModalityRegime.MSA_ONLY)

                # Simulate orphan-3D sample (no MSA)
                rec_nomsa = s0.record.copy()
                rec_nomsa["aux_flags"] = int(rec_nomsa["aux_flags"]) & ~int(AuxPresenceFlags.HAS_MSA)
                s_3d_only = replace(s0, record=rec_nomsa, deep_aa_target_f16=None)
                for ep in range(20):
                    c = build_compact_sample_numpy(s_3d_only, is_training=True, rng=make_sample_rng(42, ep, 0))
                    self.assertEqual(c.regime, ModalityRegime.STRUCT_3D_ONLY)

                # Regression: deduplicated tier_dedup_map=[0,0,0] must read shell_log1p_neff_f16[0:3] under FULL tier!
                rec_dedup = s0.record.copy()
                rec_dedup["tier_dedup_map"] = np.array([0, 0, 0], dtype=np.uint8)
                rec_dedup["shell_log1p_neff_f16"] = np.array([3.0, 2.4, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float16)
                s_dedup = replace(s0, record=rec_dedup)
                c_dedup = build_compact_sample_numpy(s_dedup, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA)
                # shell_log1p_neff channels live at offset 35 (3D) + 60 (shells) + 3 (present) = 98..101
                self.assertAlmostEqual(float(c_dedup.base_node_feat[0, 98]), 3.0 / 6.0, places=3)
                self.assertAlmostEqual(float(c_dedup.base_node_feat[0, 99]), 2.4 / 6.0, places=3)
                self.assertAlmostEqual(float(c_dedup.base_node_feat[0, 100]), 1.2 / 6.0, places=3)
                del s0, s_msa_only, s_3d_only, s_dedup, rec_no3d, rec_nomsa, rec_dedup

    def test_shallow_shell_drop_only_zeroes_shell_0_and_preserves_deeper_shells(self) -> None:
        """v1.1 shallow-shell dropout zeroes strictly shell 0 (id>70% + anchor row 0), preserving shells 1 & 2, APC-MI & INV-VEP-NO-WT-LEAK-1."""
        from dataclasses import replace

        from vep_train.constants import SHALLOWEST_PHYLO_SHELL_IDX

        self.assertEqual(SHALLOWEST_PHYLO_SHELL_IDX, 0)
        with self.assertRaises(ValueError):
            ModalityDropoutConfig(shallow_shell_drop_prob=-0.01)
        with self.assertRaises(ValueError):
            ModalityDropoutConfig(shallow_shell_drop_prob=1.01)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entry = _write_synthetic_shard(root, "shard_000.pvvshd", [0])
            manifest = {"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with PvvshdCorpus(root) as corpus:
                s0 = corpus[0]
                seq_len = int(s0.record["seq_len"])

                # Build 3 distinct non-zero shells (shell 0, shell 1, shell 2) by overriding the shard's phylo_shells_u8 view
                rec3 = s0.record.copy()
                rec3["shell_present_mask"] = 0b111  # shells 0, 1, 2 all populated for distinct tier 0
                rec3["shell_block_offset"] = 0
                rec3["shell_log1p_neff_f16"] = np.array([3.6, 2.4, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float16)

                shells_3 = np.zeros((3 * seq_len, 20), dtype=np.uint8)
                shells_3[0:seq_len, 0] = 255  # shell 0 -> AA 0
                shells_3[seq_len : 2 * seq_len, 5] = 255  # shell 1 -> AA 5
                shells_3[2 * seq_len : 3 * seq_len, 12] = 255  # shell 2 -> AA 12

                class _FakeShard:
                    def __init__(self, orig_shard: object, phylo_shells: np.ndarray) -> None:
                        self._orig = orig_shard
                        self.phylo_shells_u8 = phylo_shells

                    def __getattr__(self, name: str) -> object:
                        return getattr(self._orig, name)

                s3 = replace(s0, record=rec3, _shard=_FakeShard(s0._shard, shells_3))

                # 1. Default shallow_shell_drop_prob=0.0 matches explicit 0.0 bit-for-bit (exact RNG stream parity)
                cfg_default = ModalityDropoutConfig()
                cfg_zero = ModalityDropoutConfig(shallow_shell_drop_prob=0.0)
                c_def = build_compact_sample_numpy(
                    s3, is_training=True, forced_regime=ModalityRegime.DUAL_3D_MSA,
                    dropout_cfg=cfg_default, rng=make_sample_rng(77, 3, 0),
                )
                c_zero = build_compact_sample_numpy(
                    s3, is_training=True, forced_regime=ModalityRegime.DUAL_3D_MSA,
                    dropout_cfg=cfg_zero, rng=make_sample_rng(77, 3, 0),
                )
                np.testing.assert_array_equal(c_def.base_node_feat, c_zero.base_node_feat)
                np.testing.assert_array_equal(c_def.coord_n_ca_c_o, c_zero.coord_n_ca_c_o)
                np.testing.assert_array_equal(c_def.apc_mi_val, c_zero.apc_mi_val)

                # 2. shallow_shell_drop_prob=1.0 during training zeroes ONLY shell 0 (channels 35:55, 95, 98)
                cfg_nodrop = ModalityDropoutConfig(
                    msa_col_mask_prob=0.0, shallow_shell_drop_prob=0.0,
                    coord_noise_min_angstrom=0.0, coord_noise_max_angstrom=0.0,
                )
                cfg_drop = ModalityDropoutConfig(
                    msa_col_mask_prob=0.0, shallow_shell_drop_prob=1.0,
                    coord_noise_min_angstrom=0.0, coord_noise_max_angstrom=0.0,
                )
                for reg in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.MSA_ONLY):
                    c_keep = build_compact_sample_numpy(
                        s3, is_training=True, forced_regime=reg,
                        dropout_cfg=cfg_nodrop, rng=make_sample_rng(91, 1, 0),
                    )
                    c_drop = build_compact_sample_numpy(
                        s3, is_training=True, forced_regime=reg,
                        dropout_cfg=cfg_drop, rng=make_sample_rng(91, 1, 0),
                    )
                    # Baseline sanity: shell 0 was populated before drop
                    self.assertGreater(float(c_keep.base_node_feat[:, 35:55].sum()), 0.0)
                    self.assertGreater(float(c_keep.base_node_feat[:, 95].sum()), 0.0)
                    self.assertAlmostEqual(float(c_keep.base_node_feat[0, 98]), 3.6 / 6.0, places=3)

                    # Shell 0 frequency (35..55), presence (95), and log1p_neff (98) MUST be strictly 0.0
                    self.assertEqual(float(np.abs(c_drop.base_node_feat[:, 35:55]).max()), 0.0)
                    self.assertEqual(float(np.abs(c_drop.base_node_feat[:, 95]).max()), 0.0)
                    self.assertEqual(float(np.abs(c_drop.base_node_feat[:, 98]).max()), 0.0)

                    # Deeper shells 1 & 2 (55..95), presence (96..98), log1p_neff (99..101), tier scalars & flags (101..108),
                    # 3D block (0..35), positional block (108..117), and APC-MI edges MUST be preserved bit-for-bit!
                    np.testing.assert_array_equal(c_drop.base_node_feat[:, 0:35], c_keep.base_node_feat[:, 0:35])
                    np.testing.assert_array_equal(c_drop.base_node_feat[:, 55:95], c_keep.base_node_feat[:, 55:95])
                    np.testing.assert_array_equal(c_drop.base_node_feat[:, 96:98], c_keep.base_node_feat[:, 96:98])
                    np.testing.assert_array_equal(c_drop.base_node_feat[:, 99:117], c_keep.base_node_feat[:, 99:117])
                    np.testing.assert_array_equal(c_drop.apc_mi_val, c_keep.apc_mi_val)
                    self.assertGreater(float(c_drop.base_node_feat[:, 55:75].sum()), 0.0)
                    self.assertGreater(float(c_drop.base_node_feat[:, 75:95].sum()), 0.0)
                    self.assertAlmostEqual(float(c_drop.base_node_feat[0, 99]), 2.4 / 6.0, places=3)
                    self.assertAlmostEqual(float(c_drop.base_node_feat[0, 100]), 1.2 / 6.0, places=3)

                # 3. Eval mode (is_training=False) MUST ignore shallow_shell_drop_prob=1.0
                c_eval = build_compact_sample_numpy(
                    s3, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA,
                    dropout_cfg=cfg_drop, rng=make_sample_rng(91, 1, 0),
                )
                self.assertGreater(float(c_eval.base_node_feat[:, 35:55].sum()), 0.0)
                self.assertGreater(float(c_eval.base_node_feat[:, 95].sum()), 0.0)
                self.assertAlmostEqual(float(c_eval.base_node_feat[0, 98]), 3.6 / 6.0, places=3)

                # 4. INV-VEP-NO-WT-LEAK-1 under shallow_shell_drop_prob=1.0
                s3_mut = replace(
                    s3,
                    aa_u8=((s3.aa_u8 + 9) % 20).astype(np.uint8),
                    homolog_aa_u8=((s3.homolog_aa_u8 + 3) % 20).astype(np.uint8),
                    pvtopo_posteriors_f16=np.eye(13, dtype=np.float16)[np.arange(seq_len) % 13],
                    coord_qual_f16=np.full(seq_len, 4.2, dtype=np.float16),
                )
                c_leak_a = build_compact_sample_numpy(
                    s3, is_training=True, forced_regime=ModalityRegime.DUAL_3D_MSA,
                    dropout_cfg=cfg_drop, rng=make_sample_rng(99, 2, 0),
                )
                c_leak_b = build_compact_sample_numpy(
                    s3_mut, is_training=True, forced_regime=ModalityRegime.DUAL_3D_MSA,
                    dropout_cfg=cfg_drop, rng=make_sample_rng(99, 2, 0),
                )
                np.testing.assert_array_equal(c_leak_a.base_node_feat, c_leak_b.base_node_feat)
                del s0, s3, s3_mut, rec3


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestModelLossesAndResumeTorch(unittest.TestCase):
    def _build_synthetic_corpus_dir(self, root: Path, fold_ids: list[int]) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        entry = _write_synthetic_shard(root, "shard_000.pvvshd", fold_ids)
        manifest = {"format_magic": "PVVSHD01", "format_version": 1, "hub_cap": {}, "shards": [entry]}
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def test_inv_vep_no_wt_leak_and_no_pvtopo_or_bfactor_leak(self) -> None:
        """INV-VEP-NO-WT-LEAK-1: mutating aa_u8, homologs, pvtopo, or experimental B-factor => exact 0.0 delta."""
        from dataclasses import replace

        from vep_train.features import collate_vep_batch
        from vep_train.model import VepModelConfig, VepPottsGnn

        torch.manual_seed(123)
        cfg = VepModelConfig.for_hidden_dim(32, num_layers=2, k_neighbors=16)
        gcfg = DualGraphConfig(k_neighbors=16, dual_3d_k=12, dual_apcmi_k=4, msa_local_k=6, msa_apcmi_k=10)
        model = VepPottsGnn(cfg)
        model.eval()

        with tempfile.TemporaryDirectory() as td:
            root = self._build_synthetic_corpus_dir(Path(td), [0])
            with PvvshdCorpus(root) as corpus:
                s0 = corpus[0]
                coords = _make_helix_coords(int(s0.record["seq_len"]), seed=11)
                s_orig = replace(s0, coord_n_ca_c_o_f32=coords)
                # Mutate aa_u8, homolog_aa_u8, pvtopo_posteriors_f16, AND experimental coord_qual_f16 (B-factor)
                s_mut = replace(
                    s_orig,
                    aa_u8=((s0.aa_u8 + 7) % 20).astype(np.uint8),
                    homolog_aa_u8=((s0.homolog_aa_u8 + 5) % 20).astype(np.uint8),
                    pvtopo_posteriors_f16=np.eye(13, dtype=np.float16)[np.arange(len(s0.aa_u8)) % 13],
                    coord_qual_f16=np.full(len(s0.aa_u8), 3.75, dtype=np.float16),
                )

                for reg in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY, ModalityRegime.MSA_ONLY):
                    c1 = build_compact_sample_numpy(s_orig, is_training=False, forced_regime=reg, graph_cfg=gcfg)
                    c2 = build_compact_sample_numpy(s_mut, is_training=False, forced_regime=reg, graph_cfg=gcfg)
                    b1 = collate_vep_batch([c1])
                    b2 = collate_vep_batch([c2])
                    with torch.no_grad():
                        o1 = model(b1, return_aux=False)
                        o2 = model(b2, return_aux=False)
                    self.assertEqual(float((o1.h_i - o2.h_i).abs().max().item()), 0.0)
                    self.assertEqual(float((o1.J_ij - o2.J_ij).abs().max().item()), 0.0)
                    self.assertEqual(float((o1.indel_logits - o2.indel_logits).abs().max().item()), 0.0)
                del s0, s_orig, s_mut

    def test_inv_vep_potts_gauge_symmetry_and_exact_delta_e(self) -> None:
        """INV-VEP-POTTS-GAUGE-1: zero-sum h_i & J_ij, reciprocal symmetry, exact single & multi-mutant Delta-E."""
        from dataclasses import replace

        from vep_train.features import collate_vep_batch
        from vep_train.model import (
            VepModelConfig,
            VepPottsGnn,
            potts_total_energy,
            score_multi_mutant_delta_e,
            score_single_mutant_delta_e,
        )

        torch.manual_seed(7)
        cfg = VepModelConfig.for_hidden_dim(32, num_layers=2, k_neighbors=16)
        gcfg = DualGraphConfig(k_neighbors=16, dual_3d_k=12, dual_apcmi_k=4, msa_local_k=6, msa_apcmi_k=10)
        model = VepPottsGnn(cfg)
        model.eval()

        with tempfile.TemporaryDirectory() as td:
            root = self._build_synthetic_corpus_dir(Path(td), [0])
            with PvvshdCorpus(root) as corpus:
                s0 = replace(corpus[0], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=3))
                c = build_compact_sample_numpy(s0, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA, graph_cfg=gcfg)
                batch = collate_vep_batch([c])
                with torch.no_grad():
                    out = model(batch, return_aux=False)

                h_i = out.h_i[0]  # [L, 20]
                j_ij = out.J_ij[0]  # [L, K, 20, 20]
                # Zero-sum site fields
                self.assertLess(float(h_i.sum(dim=-1).abs().max().item()), 1.0e-5)
                # Double-centered zero-sum J_ij
                self.assertLess(float(j_ij.sum(dim=-1).abs().max().item()), 1.0e-5)
                self.assertLess(float(j_ij.sum(dim=-2).abs().max().item()), 1.0e-5)

                # Exact reciprocal symmetry & zero on non-reciprocal edges
                for i in range(c.seq_len):
                    for s in range(16):
                        r = int(c.rev_edge_slot[i, s])
                        if r < 0:
                            self.assertEqual(float(j_ij[i, s].abs().max().item()), 0.0)
                        else:
                            j_idx = int(c.nbr_idx[i, s])
                            diff = float((j_ij[i, s] - j_ij[j_idx, r].T).abs().max().item())
                            self.assertLess(diff, 1.0e-5)

                # Exact single-mutant Delta-E vs total energy difference
                wt = batch["aa_u8"]
                e_wt = float(potts_total_energy(out.h_i, out.J_ij, batch["nbr_idx"], batch["res_mask"], batch["edge_mask"], wt)[0].item())
                single_mat = score_single_mutant_delta_e(out.h_i, out.J_ij, batch["nbr_idx"], batch["edge_mask"], wt)[0]
                for pos in (0, 5, 18, 35):
                    for mut_aa in (0, 7, 19):
                        seq_m = wt.clone()
                        seq_m[0, pos] = mut_aa
                        e_mut = float(potts_total_energy(out.h_i, out.J_ij, batch["nbr_idx"], batch["res_mask"], batch["edge_mask"], seq_m)[0].item())
                        self.assertAlmostEqual(float(single_mat[pos, mut_aa].item()), e_mut - e_wt, places=4)

                # Exact multi-mutant Delta-E including epistatic neighbors!
                p0 = 10
                p1 = int(c.nbr_idx[p0, 0])
                p2 = 25
                muts = [(p0, (int(wt[0, p0]) + 3) % 20), (p1, (int(wt[0, p1]) + 5) % 20), (p2, (int(wt[0, p2]) + 11) % 20)]
                seq_multi = wt.clone()
                for p, a in muts:
                    seq_multi[0, p] = a
                e_multi = float(potts_total_energy(out.h_i, out.J_ij, batch["nbr_idx"], batch["res_mask"], batch["edge_mask"], seq_multi)[0].item())
                analytic_multi = score_multi_mutant_delta_e(h_i, j_ij, batch["nbr_idx"][0], batch["edge_mask"][0], wt[0], muts)
                self.assertAlmostEqual(analytic_multi, e_multi - e_wt, places=4)
                del s0

    def test_padding_isolation_and_all_masked_aux_zero_loss(self) -> None:
        """INV-VEP-AUX-MASK-1 & padding isolation: all-masked aux batch => exact 0.0 loss & finite grads."""
        from dataclasses import replace

        from vep_train.features import collate_vep_batch
        from vep_train.losses import VepLossWeights, compute_vep_losses
        from vep_train.model import VepModelConfig, VepPottsGnn

        torch.manual_seed(19)
        cfg = VepModelConfig.for_hidden_dim(32, num_layers=2, k_neighbors=16)
        gcfg = DualGraphConfig(k_neighbors=16, dual_3d_k=12, dual_apcmi_k=4, msa_local_k=6, msa_apcmi_k=10)
        model = VepPottsGnn(cfg)
        model.eval()

        with tempfile.TemporaryDirectory() as td:
            root = self._build_synthetic_corpus_dir(Path(td), [0, 0])
            with PvvshdCorpus(root) as corpus:
                s0 = replace(corpus[0], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=2))
                c_short = build_compact_sample_numpy(s0, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA, graph_cfg=gcfg)
                # Build a padded batch where item 1 is artificially shorter by slicing c_short
                c_shorter = replace(
                    c_short,
                    seq_len=24,
                    base_node_feat=c_short.base_node_feat[:24],
                    coord_n_ca_c_o=c_short.coord_n_ca_c_o[:24],
                    coord_mask=c_short.coord_mask[:24],
                    nbr_idx=np.minimum(c_short.nbr_idx[:24], 23),
                    edge_mask=(c_short.edge_mask[:24] & (c_short.nbr_idx[:24] < 24)),
                    has_3d_edge=(c_short.has_3d_edge[:24] & (c_short.nbr_idx[:24] < 24)),
                    rev_edge_slot=compute_reciprocal_edge_slots(
                        np.minimum(c_short.nbr_idx[:24], 23),
                        (c_short.edge_mask[:24] & (c_short.nbr_idx[:24] < 24)),
                    ),
                    apc_mi_val=c_short.apc_mi_val[:24],
                    aa_u8=c_short.aa_u8[:24],
                    homolog_aa_u8=c_short.homolog_aa_u8[:, :24],
                    deep_aa_target=c_short.deep_aa_target[:24],
                    deep_msa_valid=c_short.deep_msa_valid[:24],
                    aux_site_flags=c_short.aux_site_flags[:24],
                    aux_cont=c_short.aux_cont[:24],
                    pvtopo_target=c_short.pvtopo_target[:24],
                    phylo_kingdom_rate=c_short.phylo_kingdom_rate[:24],
                )

                b_single = collate_vep_batch([c_shorter])
                b_pair = collate_vep_batch([c_shorter, c_short])
                with torch.no_grad():
                    o_single = model(b_single, return_aux=False)
                    o_pair = model(b_pair, return_aux=False)
                self.assertLess(float((o_single.h_i[0] - o_pair.h_i[0, :24]).abs().max().item()), 1.0e-5)
                self.assertEqual(float(o_pair.h_i[0, 24:].abs().max().item()), 0.0)
                self.assertEqual(float(o_pair.J_ij[0, 24:].abs().max().item()), 0.0)

                # All-masked aux batch test (`INV-VEP-AUX-MASK-1`)
                model.train()
                b_masked = collate_vep_batch([c_short])
                b_masked["aux_flags"].zero_()
                b_masked["aux_site_flags"].zero_()
                b_masked["deep_msa_valid"].zero_()
                b_masked["aux_cont"].fill_(float("nan"))
                b_masked["phylo_kingdom_rate"].fill_(float("nan"))

                out_tr = model(b_masked, return_aux=True)
                loss_b = compute_vep_losses(out_tr, b_masked, VepLossWeights())
                self.assertEqual(float(loss_b.aux_interface.item()), 0.0)
                self.assertEqual(float(loss_b.aux_func_sites.item()), 0.0)
                self.assertEqual(float(loss_b.aux_dynamics.item()), 0.0)
                self.assertEqual(float(loss_b.aux_pvtopo.item()), 0.0)
                self.assertEqual(float(loss_b.aux_phylo_rate.item()), 0.0)
                self.assertTrue(bool(torch.isfinite(loss_b.total).item()))
                loss_b.total.backward()
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(bool(torch.all(torch.isfinite(p.grad)).item()), f"Non-finite grad on {name}")

                # Mixed valid + NaN batch test (`NaN * 0.0 == NaN` regression guard for INV-VEP-AUX-MASK-1)
                model.zero_grad(set_to_none=True)
                b_mixed = collate_vep_batch([c_short])
                b_mixed["aux_flags"].fill_(
                    int(
                        AuxPresenceFlags.HAS_MSA
                        | AuxPresenceFlags.CONFORMER_RMSF
                        | AuxPresenceFlags.NORM_BFACTOR
                        | AuxPresenceFlags.PHYLO_KINGDOM_RATE
                        | AuxPresenceFlags.PVTOPO_V2
                    )
                )
                b_mixed["aux_site_flags"].fill_(
                    int(ResidueAuxBits.HAS_MSA_COL | ResidueAuxBits.RMSF_VALID | ResidueAuxBits.BFACTOR_VALID)
                )
                # Put valid values on half the residues/channels and NaN on the other half!
                b_mixed["aux_cont"][:, :10, 0] = 0.5
                b_mixed["aux_cont"][:, 10:, 0] = float("nan")
                b_mixed["aux_cont"][:, :, 1] = float("nan")
                b_mixed["aux_cont"][:, :10, 2:4] = 0.2
                b_mixed["aux_cont"][:, 10:, 2:4] = float("nan")
                b_mixed["phylo_kingdom_rate"][:, :10, :] = 0.3
                b_mixed["phylo_kingdom_rate"][:, 10:, :] = float("nan")
                b_mixed["pvtopo_target"][:, 10:, :] = float("nan")

                out_mix = model(b_mixed, return_aux=True)
                loss_mix = compute_vep_losses(out_mix, b_mixed, VepLossWeights())
                self.assertTrue(bool(torch.isfinite(loss_mix.total).item()))
                self.assertGreater(float(loss_mix.aux_dynamics.item()), 0.0)
                self.assertGreater(float(loss_mix.aux_phylo_rate.item()), 0.0)
                self.assertGreater(float(loss_mix.indel_bce.item()), 0.0)
                loss_mix.total.backward()
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(bool(torch.all(torch.isfinite(p.grad)).item()), f"Non-finite mixed grad on {name}")
                del s0

    def test_inv_vep_resume_atomic_and_fail_closed_mismatch(self) -> None:
        """INV-VEP-RESUME-1: atomic checkpoint + orphan sweep + torn jsonl recovery + mismatch fail-closed."""
        from vep_train.model import VepModelConfig
        from vep_train.train import VepTrainConfig, load_validated_metrics_jsonl, train_vep_model

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = self._build_synthetic_corpus_dir(root / "shards", [0, 0, 0, 0, 1, 1])
            out_dir = root / "run"

            mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
            tcfg1 = VepTrainConfig(
                val_fold=1, epochs=1, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=11,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res1 = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg1, device=torch.device("cpu")
            )
            self.assertEqual(res1["epochs_completed"], 1)
            self.assertTrue((out_dir / "last.pt").is_file())
            self.assertTrue((out_dir / "best.pt").is_file())

            # Inject orphan temp dir + torn trailing line in metrics.jsonl
            orphan_dir = out_dir / ".tmp_hf_snap_stale"
            orphan_dir.mkdir()
            (orphan_dir / "stale.bin").write_bytes(b"1234")
            with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
                fh.write('{"epoch": 2, "torn_json')

            # Resume for epoch 2
            tcfg2 = VepTrainConfig(
                val_fold=1, epochs=2, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=11,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res2 = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg2,
                device=torch.device("cpu"), resume_path=out_dir / "last.pt",
            )
            self.assertEqual(res2["epochs_completed"], 2)
            self.assertGreater(res2["global_step"], res1["global_step"])
            self.assertFalse(orphan_dir.exists())
            rows = load_validated_metrics_jsonl(out_dir / "metrics.jsonl")
            self.assertEqual([r["epoch"] for r in rows], [1, 2])

            # Mismatched config MUST fail closed!
            bad_mcfg = VepModelConfig.for_hidden_dim(48, num_layers=1, k_neighbors=16)
            with self.assertRaises(ValueError):
                train_vep_model(
                    shards_dir=shard_dir, out_dir=out_dir, model_cfg=bad_mcfg, train_cfg=tcfg2,
                    device=torch.device("cpu"), resume_path=out_dir / "last.pt",
                )

            # Resuming from best.pt (which lacks ema_meta) MUST preserve EMA weights & ema.num_updates >= global_step!
            best_loaded = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
            prev_step = int(best_loaded["global_step"])
            tcfg3 = VepTrainConfig(
                val_fold=1, epochs=3, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=999,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res3 = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg3,
                device=torch.device("cpu"), resume_path=out_dir / "best.pt",
            )
            self.assertEqual(res3["epochs_completed"], 3)
            self.assertTrue(np.isfinite(res3["best_val_nll"]))
            last3 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertGreater(int(last3["ema_meta"]["num_updates"]), prev_step)

    def test_vectorized_auroc_with_ties(self) -> None:
        from vep_train.evaluate import compute_auroc_numpy

        self.assertAlmostEqual(compute_auroc_numpy(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])), 1.0, places=6)
        self.assertAlmostEqual(compute_auroc_numpy(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])), 0.5, places=6)
        # Tied middle values: scores [0.1, 0.5, 0.5, 0.9], labels [0, 1, 0, 1] -> pos ranks = [2.5, 4] = 6.5 -> (6.5 - 3)/4 = 0.875
        self.assertAlmostEqual(compute_auroc_numpy(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0, 1, 0, 1])), 0.875, places=6)

    def test_model_ema_foreach_matches_scalar_loop(self) -> None:
        """INV-VEP-EMA-FOREACH-1: batched _foreach_lerp_ ModelEma matches scalar loop (< 1e-6)."""
        from vep_train.model import VepModelConfig, VepPottsGnn
        from vep_train.train import ModelEma

        torch.manual_seed(17)
        cfg = VepModelConfig.for_hidden_dim(32, num_layers=2, k_neighbors=16)
        model = VepPottsGnn(cfg)
        ema_fast = ModelEma(model, decay=0.999)
        self.assertTrue(ema_fast._can_foreach)

        # Reference scalar EMA shadow dictionary
        ref_shadow = {
            name: p.detach().to(torch.float32).clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        # Test both early warmup steps (1..10) and steady-state high-decay steps (10000..10005)
        for step_idx in list(range(1, 11)) + [10_000, 10_001, 10_002]:
            if step_idx == 10_000:
                ema_fast.num_updates = 9_999
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
            ema_fast.update(model)
            d_eff = ema_fast.effective_decay(step_idx)
            one_minus_d = 1.0 - d_eff
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in ref_shadow:
                        ref_shadow[name].mul_(d_eff).add_(p.detach().to(torch.float32), alpha=one_minus_d)

        max_diff = 0.0
        for name, ref_t in ref_shadow.items():
            diff = float((ema_fast.shadow[name] - ref_t).abs().max().item())
            max_diff = max(max_diff, diff)
        self.assertLess(max_diff, 1.0e-6)

        # Verify post-init model.to(dtype) live parameter tracking: foreach -> fallback -> foreach
        model.to(dtype=torch.bfloat16)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.25)
        ema_fast.update(model)
        self.assertFalse(ema_fast._can_foreach)
        d_bf16 = ema_fast.effective_decay(ema_fast.num_updates)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ref_shadow:
                    ref_shadow[name].mul_(d_bf16).add_(p.detach().to(torch.float32), alpha=1.0 - d_bf16)
        for name, ref_t in ref_shadow.items():
            self.assertLess(float((ema_fast.shadow[name] - ref_t).abs().max().item()), 1.0e-5)

        # Restoring fp32 re-enables foreach fast path automatically
        model.to(dtype=torch.float32)
        ema_fast.update(model)
        self.assertTrue(ema_fast._can_foreach)

    def test_persistent_workers_advance_epoch_rng(self) -> None:
        """INV-VEP-PERSIST-EPOCH-1: persistent_workers=True (num_workers=2) advances epoch & RNG across Epochs 1->2->3."""
        import multiprocessing as mp
        from torch.utils.data import DataLoader

        from vep_train.evaluate import shutdown_dataloader_workers
        from vep_train.features import (
            VepShardTorchDataset,
            collate_vep_batch,
            scan_corpus_metadata,
        )

        with tempfile.TemporaryDirectory() as td:
            shard_dir = self._build_synthetic_corpus_dir(Path(td) / "shards", [0] * 12)
            shard_files, metas = scan_corpus_metadata(shard_dir, folds={0})
            gcfg = DualGraphConfig.for_k(k_neighbors=16)
            dcfg = ModalityDropoutConfig(coord_noise_min_angstrom=0.05, coord_noise_max_angstrom=0.25)

            ds = VepShardTorchDataset(
                shard_dir=shard_dir,
                shard_files=shard_files,
                metas=metas,
                is_training=True,
                graph_cfg=gcfg,
                dropout_cfg=dcfg,
                base_seed=101,
            )
            sampler = TokenBudgetBatchSampler(
                metas=metas,
                max_tokens=256,
                max_batch_size=4,
                max_effective_len=512,
                shuffle=True,
                seed=101,
                include_epoch=True,
            )
            mp_ctx = mp.get_context("forkserver") if "forkserver" in mp.get_all_start_methods() else None
            loader = DataLoader(
                ds,
                batch_sampler=sampler,
                num_workers=2,
                collate_fn=collate_vep_batch,
                persistent_workers=True,
                multiprocessing_context=mp_ctx,
            )
            per_epoch_by_acc: dict[int, dict[str, tuple[int, np.ndarray]]] = {}
            try:
                for ep in (1, 2, 3):
                    sampler.set_epoch(ep)
                    seen: dict[str, tuple[int, np.ndarray]] = {}
                    for batch in loader:
                        for b_idx, acc in enumerate(batch["accessions"]):
                            seen[acc] = (
                                int(batch["regimes"][b_idx].item()),
                                batch["coord_n_ca_c_o"][b_idx].numpy().copy(),
                            )
                    self.assertEqual(len(seen), 12)
                    per_epoch_by_acc[ep] = seen
            finally:
                shutdown_dataloader_workers(loader)
                ds.close()

            # Verify worker-observed RNG genuinely advanced across epochs (not frozen at Epoch 1)
            diff_12 = sum(
                1
                for acc in per_epoch_by_acc[1]
                if per_epoch_by_acc[1][acc][0] != per_epoch_by_acc[2][acc][0]
                or not np.allclose(per_epoch_by_acc[1][acc][1], per_epoch_by_acc[2][acc][1])
            )
            diff_23 = sum(
                1
                for acc in per_epoch_by_acc[2]
                if per_epoch_by_acc[2][acc][0] != per_epoch_by_acc[3][acc][0]
                or not np.allclose(per_epoch_by_acc[2][acc][1], per_epoch_by_acc[3][acc][1])
            )
            self.assertGreater(diff_12, 0)
            self.assertGreater(diff_23, 0)

            # Verify exact bit-for-bit match against deterministic in-process Epoch 2 sample
            ref_ds = VepShardTorchDataset(
                shard_dir=shard_dir,
                shard_files=shard_files,
                metas=metas,
                is_training=True,
                graph_cfg=gcfg,
                dropout_cfg=dcfg,
                base_seed=101,
            )
            try:
                ref_ds.set_epoch(2)
                for idx in range(len(metas)):
                    rec = ref_ds[idx]
                    w_reg, w_coord = per_epoch_by_acc[2][rec.accession]
                    self.assertEqual(w_reg, int(rec.regime))
                    np.testing.assert_array_equal(w_coord, rec.coord_n_ca_c_o)
            finally:
                ref_ds.close()

    def test_eval_every_schedule_and_metrics_schema(self) -> None:
        """INV-VEP-EVAL-MODE-1: --eval-every 3 runs full on ep 1, 3, final(5) and fast_dual_only on ep 2, 4."""
        from vep_train.evaluate import EvalMode
        from vep_train.model import VepModelConfig
        from vep_train.train import VepTrainConfig, load_validated_metrics_jsonl, train_vep_model

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = self._build_synthetic_corpus_dir(root / "shards", [0, 0, 0, 0, 1, 1])
            out_dir = root / "run_eval_every"

            mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
            tcfg = VepTrainConfig(
                val_fold=1, epochs=5, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=13, eval_every=3,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg, device=torch.device("cpu")
            )
            self.assertEqual(res["epochs_completed"], 5)
            self.assertTrue((out_dir / "best.pt").is_file())
            rows = load_validated_metrics_jsonl(out_dir / "metrics.jsonl")
            self.assertEqual([r["epoch"] for r in rows], [1, 2, 3, 4, 5])

            expected_modes = [
                EvalMode.FULL_3_REGIME.value,  # ep 1 (first)
                EvalMode.FAST_DUAL_ONLY.value,  # ep 2 (off)
                EvalMode.FULL_3_REGIME.value,  # ep 3 (3 % 3 == 0)
                EvalMode.FAST_DUAL_ONLY.value,  # ep 4 (off)
                EvalMode.FULL_3_REGIME.value,  # ep 5 (final)
            ]
            self.assertEqual([r["eval_mode"] for r in rows], expected_modes)

            for row in rows:
                self.assertGreaterEqual(float(row["train_secs"]), 0.0)
                self.assertGreaterEqual(float(row["eval_secs"]), 0.0)
                self.assertGreater(float(row["train_tokens_per_sec"]), 0.0)
                self.assertTrue(np.isfinite(float(row["val_metric_nll"])))
                gate = row["eval"]["monotonicity_gate"]
                if row["eval_mode"] == EvalMode.FULL_3_REGIME.value:
                    self.assertTrue(gate["checked_this_epoch"])
                    self.assertIsInstance(gate["passed"], bool)
                    self.assertIsNotNone(row["eval"]["bimodal_regimes"]["3d_only"])
                    self.assertIsNotNone(row["eval"]["bimodal_regimes"]["msa_only"])
                else:
                    self.assertFalse(gate["checked_this_epoch"])
                    self.assertIsNone(gate["passed"])
                    self.assertIsNone(row["eval"]["bimodal_regimes"]["3d_only"])
                    self.assertIsNone(row["eval"]["bimodal_regimes"]["msa_only"])

            self.assertEqual(rows[1]["eval"]["monotonicity_gate"]["last_checked_epoch"], 1)
            self.assertEqual(rows[3]["eval"]["monotonicity_gate"]["last_checked_epoch"], 3)

    def test_cross_checkpoint_unfused_to_fused_and_eval_every_resume(self) -> None:
        """INV-VEP-OPT-RESUME-1: unfused AdamW / eval_every=1 legacy last.pt resumes cleanly into fused + eval_every=5."""
        import copy

        from vep_train.evaluate import EvalMode
        from vep_train.model import VepModelConfig, VepPottsGnn
        from vep_train.train import (
            VepTrainConfig,
            build_optimizer,
            load_optimizer_state_dict_compat,
            load_validated_metrics_jsonl,
            train_vep_model,
        )

        # Part 1: Direct optimizer state_dict migration unfused -> fused preserves fused=True & exact step parity
        torch.manual_seed(23)
        mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
        m_unfused = VepPottsGnn(mcfg)
        opt_u = build_optimizer(m_unfused, lr=1e-3, weight_decay=1e-2, fused=False)
        for p in m_unfused.parameters():
            p.grad = torch.randn_like(p) * 0.1
        opt_u.step()
        saved_unfused_sd = copy.deepcopy(opt_u.state_dict())

        m_fused = VepPottsGnn(mcfg)
        m_fused.load_state_dict(m_unfused.state_dict())
        opt_f = build_optimizer(m_fused, lr=1e-3, weight_decay=1e-2, fused=True)
        load_optimizer_state_dict_compat(opt_f, saved_unfused_sd)
        if opt_f.param_groups[0].get("fused") is not None:
            # On PyTorch builds supporting CPU fused AdamW, verify fused=True was preserved!
            self.assertTrue(bool(opt_f.param_groups[0]["fused"]))

        grads = [torch.randn_like(p) * 0.1 for p in m_unfused.parameters()]
        for p_u, p_f, g in zip(m_unfused.parameters(), m_fused.parameters(), grads):
            p_u.grad = g.clone()
            p_f.grad = g.clone()
        opt_u.step()
        opt_f.step()
        for p_u, p_f in zip(m_unfused.parameters(), m_fused.parameters()):
            self.assertLess(float((p_u - p_f).abs().max().item()), 1.0e-6)

        # Part 2: End-to-end legacy last.pt (without eval_every/profile_steps, unfused AdamW) -> resume with eval_every=5
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = self._build_synthetic_corpus_dir(root / "shards", [0, 0, 0, 0, 1, 1])
            out_dir = root / "run_compat"

            tcfg1 = VepTrainConfig(
                val_fold=1, epochs=1, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=31, eval_every=1,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res1 = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg1, device=torch.device("cpu")
            )
            # Strip new keys from last.pt & metrics.jsonl to mimic pre-Phase-2C live A100 checkpoint
            last_p = out_dir / "last.pt"
            ckpt = torch.load(last_p, map_location="cpu", weights_only=False)
            ckpt["train_config"].pop("eval_every", None)
            ckpt["train_config"].pop("profile_steps", None)
            for pg in ckpt["optimizer_state_dict"]["param_groups"]:
                pg["fused"] = None
            torch.save(ckpt, last_p)

            rows1 = load_validated_metrics_jsonl(out_dir / "metrics.jsonl")
            rows1[0].pop("eval_mode", None)
            rows1[0]["eval"]["monotonicity_gate"].pop("checked_this_epoch", None)
            (out_dir / "metrics.jsonl").write_text(json.dumps(rows1[0]) + "\n", encoding="utf-8")

            tcfg2 = VepTrainConfig(
                val_fold=1, epochs=3, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=31, eval_every=5,
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res2 = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg2,
                device=torch.device("cpu"), resume_path=last_p,
            )
            self.assertEqual(res2["epochs_completed"], 3)
            self.assertGreater(res2["global_step"], res1["global_step"])
            rows2 = load_validated_metrics_jsonl(out_dir / "metrics.jsonl")
            self.assertEqual([r["epoch"] for r in rows2], [1, 2, 3])
            self.assertEqual(rows2[1]["eval_mode"], EvalMode.FAST_DUAL_ONLY.value)
            self.assertEqual(rows2[1]["eval"]["monotonicity_gate"]["last_checked_epoch"], 1)
            self.assertEqual(rows2[2]["eval_mode"], EvalMode.FULL_3_REGIME.value)
            last2 = torch.load(last_p, map_location="cpu", weights_only=False)
            self.assertEqual(int(last2["ema_meta"]["num_updates"]), int(res2["global_step"]))

    def test_compiled_eval_observes_inplace_ema_weights(self) -> None:
        """INV-VEP-COMPILE-EVAL-1: compiled eval evaluates in-place swapped EMA weights (not stale raw weights)."""
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile not available")

        from vep_train.evaluate import evaluate_cohort_regime
        from vep_train.features import scan_corpus_metadata
        from vep_train.model import VepModelConfig, VepPottsGnn
        from vep_train.train import ModelEma, unwrap_model

        torch.manual_seed(41)
        mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
        gcfg = DualGraphConfig.for_k(k_neighbors=16)
        raw_model = VepPottsGnn(mcfg)
        ema = ModelEma(raw_model, decay=0.9)
        compiled = torch.compile(raw_model, dynamic=True, backend="aot_eager")

        with tempfile.TemporaryDirectory() as td:
            shard_dir = self._build_synthetic_corpus_dir(Path(td) / "shards", [1, 1, 1])
            shard_files, val_metas = scan_corpus_metadata(shard_dir, folds={1})

            # Warm up compiled eval with raw weights, then perturb raw weights away from EMA
            raw_before = evaluate_cohort_regime(
                compiled, shard_dir, shard_files, val_metas,
                regime=ModalityRegime.DUAL_3D_MSA, device=torch.device("cpu"),
                graph_cfg=gcfg, eval_max_tokens=256, max_batch_size=4,
            )
            with torch.no_grad():
                for p in unwrap_model(compiled).parameters():
                    p.add_(0.4)

            raw_shifted = evaluate_cohort_regime(
                compiled, shard_dir, shard_files, val_metas,
                regime=ModalityRegime.DUAL_3D_MSA, device=torch.device("cpu"),
                graph_cfg=gcfg, eval_max_tokens=256, max_batch_size=4,
            )
            with ema.apply_to(compiled):
                ema_compiled = evaluate_cohort_regime(
                    compiled, shard_dir, shard_files, val_metas,
                    regime=ModalityRegime.DUAL_3D_MSA, device=torch.device("cpu"),
                    graph_cfg=gcfg, eval_max_tokens=256, max_batch_size=4,
                )
                ema_eager = evaluate_cohort_regime(
                    unwrap_model(compiled), shard_dir, shard_files, val_metas,
                    regime=ModalityRegime.DUAL_3D_MSA, device=torch.device("cpu"),
                    graph_cfg=gcfg, eval_max_tokens=256, max_batch_size=4,
                )
            raw_restored = evaluate_cohort_regime(
                compiled, shard_dir, shard_files, val_metas,
                regime=ModalityRegime.DUAL_3D_MSA, device=torch.device("cpu"),
                graph_cfg=gcfg, eval_max_tokens=256, max_batch_size=4,
            )

            self.assertAlmostEqual(float(ema_compiled["wt_nll"]), float(ema_eager["wt_nll"]), places=5)
            self.assertAlmostEqual(float(ema_compiled["wt_nll"]), float(raw_before["wt_nll"]), places=5)
            self.assertGreater(abs(float(raw_shifted["wt_nll"]) - float(ema_compiled["wt_nll"])), 1.0e-3)
            self.assertAlmostEqual(float(raw_restored["wt_nll"]), float(raw_shifted["wt_nll"]), places=5)

    def test_profile_steps_exports_trace_and_summary(self) -> None:
        """INV-VEP-PROFILE-1: --profile-steps 2 writes atomic profile_trace.json.gz + profile_summary.txt cleanly."""
        import gzip

        from vep_train.model import VepModelConfig
        from vep_train.train import VepTrainConfig, train_vep_model

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = self._build_synthetic_corpus_dir(root / "shards", [0, 0, 0, 0, 0, 0, 1, 1])
            out_dir = root / "run_prof"

            mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)
            tcfg = VepTrainConfig(
                val_fold=1, epochs=2, lr=1e-3, lr_min=1e-4, warmup_steps=2,
                ema_decay=0.9, amp="none", num_workers=0, seed=55, profile_steps=2,
                batch=TokenBatchConfig(max_tokens=128, max_batch_size=2, eval_max_tokens=256),
            )
            res = train_vep_model(
                shards_dir=shard_dir, out_dir=out_dir, model_cfg=mcfg, train_cfg=tcfg, device=torch.device("cpu")
            )
            self.assertEqual(res["epochs_completed"], 2)

            trace_gz = out_dir / "profile_trace.json.gz"
            summary_txt = out_dir / "profile_summary.txt"
            self.assertTrue(trace_gz.is_file())
            self.assertTrue(summary_txt.is_file())

            trace_obj = json.loads(gzip.decompress(trace_gz.read_bytes()).decode("utf-8"))
            self.assertIn("traceEvents", trace_obj)
            event_names = {ev.get("name", "") for ev in trace_obj["traceEvents"] if isinstance(ev, dict)}
            self.assertIn("forward", event_names)
            self.assertIn("backward", event_names)
            self.assertIn("optim_and_ema", event_names)

            summary_str = summary_txt.read_text(encoding="utf-8")
            self.assertIn("self_cpu_time_total", summary_str)
            self.assertIn("cpu_time_total", summary_str)
            self.assertGreater(len(summary_str), 200)
            # Zero leftover .tmp_* files
            self.assertEqual([p.name for p in out_dir.iterdir() if p.name.startswith(".tmp_")], [])

    def test_embedding_neighbor_gather_parity_and_compiled_backward(self) -> None:
        """INV-VEP-GATHER-BW-1: F.embedding neighbor gather matches reference torch.gather (<1e-6 fp32, <1e-3 bf16)
        and lowers compiled backward to embedding_dense_backward / fp32 atomic_add with 0 scatter_reduce_ & 0 recompiles."""
        import copy

        from vep_train.model import (
            EdgeGatedMpnnLayer,
            VepModelConfig,
            VepPottsGnn,
            _build_flat_edge_idx,
        )

        def _ref_gather(node_feat: torch.Tensor, nbr_idx: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, k = nbr_idx.shape
            c = node_feat.shape[-1]
            safe_nbr = torch.where(edge_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
            flat_idx = safe_nbr.reshape(bsz, seq_len * k).unsqueeze(-1).expand(bsz, seq_len * k, c)
            return torch.gather(node_feat, dim=1, index=flat_idx).reshape(bsz, seq_len, k, c)

        def _ref_layer_forward(
            layer: EdgeGatedMpnnLayer,
            h: torch.Tensor,
            e: torch.Tensor,
            nbr_idx: torch.Tensor,
            res_mask: torch.Tensor,
            edge_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            res_mask_f = res_mask.unsqueeze(-1).to(h.dtype)
            edge_mask_f = edge_mask.unsqueeze(-1).to(e.dtype)
            h_n = layer.norm_node(h)
            e_n = layer.norm_edge(e)
            m_self = layer.w1_self(h_n).unsqueeze(2)
            m_nbr = _ref_gather(layer.w1_nbr(h_n), nbr_idx, edge_mask)
            m_edge = layer.w1_edge(e_n)
            m_mid = torch.nn.functional.gelu(layer.w2(torch.nn.functional.gelu(m_self + m_nbr + m_edge)))
            m_val = layer.w3(m_mid)
            m_gate = torch.sigmoid(layer.w_gate(m_mid))
            deg = edge_mask_f.sum(dim=2).clamp_min(1.0)
            dh = ((m_gate * m_val) * edge_mask_f).sum(dim=2) / deg
            h = (h + layer.drop(dh)) * res_mask_f
            h = layer.global_ctx(h, res_mask)
            h_ffn = layer.ffn2(layer.drop(torch.nn.functional.gelu(layer.ffn1(layer.norm_ffn(h)))))
            h = (h + layer.drop(h_ffn)) * res_mask_f
            h_en = layer.norm_edge_node(h)
            e_self = layer.e1_self(h_en).unsqueeze(2)
            e_nbr = _ref_gather(layer.e1_nbr(h_en), nbr_idx, edge_mask)
            de = layer.e2(torch.nn.functional.gelu(e_self + e_nbr + layer.e1_edge(e_n)))
            e = (e + layer.drop(de)) * edge_mask_f
            return h, e

        # Part 1: Exact forward & backward parity vs reference torch.gather on padded + masked-edge batches
        torch.manual_seed(73)
        cfg = VepModelConfig.for_hidden_dim(32, num_layers=2, k_neighbors=16, dropout=0.0)
        layer_ref = EdgeGatedMpnnLayer(cfg)
        layer_new = EdgeGatedMpnnLayer(cfg)
        layer_new.load_state_dict(copy.deepcopy(layer_ref.state_dict()))

        bsz, seq_len, k, dim = 3, 24, 16, cfg.hidden_dim
        res_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
        res_mask[1, 14:] = False
        res_mask[2, 19:] = False
        edge_mask = torch.ones(bsz, seq_len, k, dtype=torch.bool)
        edge_mask[1, 14:, :] = False
        edge_mask[2, 19:, :] = False
        edge_mask[0, :, k - 4 :] = False  # partial invalid edges on valid residues
        nbr_idx = torch.randint(0, seq_len, (bsz, seq_len, k), dtype=torch.long)
        nbr_idx[~edge_mask] = -1  # intentionally out-of-bounds on invalid edges

        for use_bf16, fwd_tol, grad_tol in ((False, 1.0e-6, 1.0e-6), (True, 1.0e-3, 1.0e-3)):
            layer_ref.zero_grad(set_to_none=True)
            layer_new.zero_grad(set_to_none=True)
            h_base = torch.randn(bsz, seq_len, dim) * res_mask.unsqueeze(-1).float()
            e_base = torch.randn(bsz, seq_len, k, dim) * edge_mask.unsqueeze(-1).float()
            h1 = h_base.clone().requires_grad_(True)
            e1 = e_base.clone().requires_grad_(True)
            h2 = h_base.clone().requires_grad_(True)
            e2 = e_base.clone().requires_grad_(True)

            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                ho1, eo1 = _ref_layer_forward(layer_ref, h1, e1, nbr_idx, res_mask, edge_mask)
                ho2, eo2 = layer_new(h2, e2, nbr_idx, res_mask, edge_mask)
                # Also verify precomputed flat_edge_idx matches standalone call bit-for-bit
                flat_idx = _build_flat_edge_idx(nbr_idx, edge_mask)
                ho3, eo3 = layer_new(h2.detach(), e2.detach(), nbr_idx, res_mask, edge_mask, flat_edge_idx=flat_idx)

            self.assertEqual(float((ho2.detach() - ho3).abs().max().item()), 0.0)
            self.assertEqual(float((eo2.detach() - eo3).abs().max().item()), 0.0)
            self.assertLessEqual(float((ho1 - ho2).abs().max().item()), fwd_tol)
            self.assertLessEqual(float((eo1 - eo2).abs().max().item()), fwd_tol)

            loss1 = (ho1.float() ** 2).mean() + (eo1.float() ** 2).mean()
            loss2 = (ho2.float() ** 2).mean() + (eo2.float() ** 2).mean()
            loss1.backward()
            loss2.backward()

            assert h1.grad is not None and h2.grad is not None
            assert e1.grad is not None and e2.grad is not None
            self.assertLessEqual(float((h1.grad - h2.grad).abs().max().item()), grad_tol)
            self.assertLessEqual(float((e1.grad - e2.grad).abs().max().item()), grad_tol)
            for (n1, p1), (n2, p2) in zip(layer_ref.named_parameters(), layer_new.named_parameters()):
                self.assertEqual(n1, n2)
                if p1.grad is not None:
                    assert p2.grad is not None
                    self.assertLessEqual(
                        float((p1.grad - p2.grad).abs().max().item()),
                        grad_tol,
                        msg=f"grad mismatch on {n1} (bf16={use_bf16})",
                    )

        # Part 2: Verify compiled backward emits embedding_dense_backward (0 scatter_reduce_, 0 bf16 scatter, 0 recompiles)
        if not hasattr(torch, "compile"):
            return

        from functorch.compile import make_boxed_func
        from torch._functorch.aot_autograd import aot_module_simplified
        from torch._inductor.decomposition import select_decomp_table

        def _make_batch(b: int, l: int, seed: int) -> dict[str, torch.Tensor]:
            gen = torch.Generator().manual_seed(seed)
            rm = torch.ones(b, l, dtype=torch.bool)
            em = torch.ones(b, l, 16, dtype=torch.bool)
            ni = torch.randint(0, l, (b, l, 16), generator=gen)
            rm[1, l // 2 :] = False
            em[1, l // 2 :, :] = False
            ni[1, l // 2 :, :] = -1
            return {
                "base_node_feat": torch.randn(b, l, 117, generator=gen),
                "coord_n_ca_c_o": torch.randn(b, l, 4, 3, generator=gen) * 5.0,
                "coord_mask": rm.clone(),
                "regimes": torch.randint(0, 3, (b,), generator=gen),
                "nbr_idx": ni,
                "res_mask": rm,
                "edge_mask": em,
                "has_3d_edge": em.clone(),
                "rev_edge_slot": torch.full((b, l, 16), -1, dtype=torch.long),
                "apc_mi_val": torch.rand(b, l, 16, generator=gen),
            }

        model = VepPottsGnn(cfg)
        model.train()
        torch._dynamo.reset()

        raw_bw_ops: list[tuple[str, torch.dtype | None]] = []
        compile_calls = 0

        def _raw_aot_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
            nonlocal compile_calls
            compile_calls += 1

            def _fw(fw_gm: torch.fx.GraphModule, _in: list[torch.Tensor]) -> object:
                return make_boxed_func(fw_gm.forward)

            def _bw(bw_gm: torch.fx.GraphModule, _in: list[torch.Tensor]) -> object:
                for node in bw_gm.graph.nodes:
                    if node.op == "call_function":
                        target_s = str(node.target)
                        if any(tok in target_s for tok in ("scatter", "index_put", "embedding_dense_backward")):
                            meta = node.meta.get("val", None)
                            raw_bw_ops.append((target_s, getattr(meta, "dtype", None)))
                return make_boxed_func(bw_gm.forward)

            return aot_module_simplified(gm, example_inputs, fw_compiler=_fw, bw_compiler=_bw)

        compiled = torch.compile(model, dynamic=True, backend=_raw_aot_backend)
        shapes = ((2, 20), (3, 24), (4, 28))
        compile_after_first = 0
        for step_idx, (b, l) in enumerate(shapes):
            model.zero_grad(set_to_none=True)
            batch = _make_batch(b, l, seed=100 + step_idx)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                out = compiled(batch, return_aux=False)
            (out.h_i.sum() + out.J_ij.sum() + out.indel_logits.sum()).backward()
            if step_idx == 0:
                compile_after_first = compile_calls

        # Zero recompiles across shapes 2 & 3!
        self.assertEqual(compile_calls, compile_after_first)
        # Neighbor gathers emit embedding_dense_backward (2 * num_layers = 4) + 1 modality_emb, 0 scatter_add/scatter_reduce!
        emb_bw_count = sum(1 for op, _ in raw_bw_ops if "embedding_dense_backward" in op)
        bad_scatter_count = sum(1 for op, _ in raw_bw_ops if "scatter_add" in op or "scatter_reduce" in op)
        self.assertEqual(emb_bw_count, 2 * cfg.num_layers + 1)
        self.assertEqual(bad_scatter_count, 0)

        # Also verify Inductor decomposition promotes ALL bf16 embedding_dense_backward ops to fp32 (zero bf16 scatters)
        torch._dynamo.reset()
        decomps = select_decomp_table()
        ind_bw_ops: list[tuple[str, torch.dtype | None]] = []

        def _ind_decomp_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
            def _fw(fw_gm: torch.fx.GraphModule, _in: list[torch.Tensor]) -> object:
                return make_boxed_func(fw_gm.forward)

            def _bw(bw_gm: torch.fx.GraphModule, _in: list[torch.Tensor]) -> object:
                for node in bw_gm.graph.nodes:
                    if node.op == "call_function":
                        target_s = str(node.target)
                        if any(tok in target_s for tok in ("scatter", "index_put", "embedding_dense_backward")):
                            meta = node.meta.get("val", None)
                            ind_bw_ops.append((target_s, getattr(meta, "dtype", None)))
                return make_boxed_func(bw_gm.forward)

            return aot_module_simplified(
                gm, example_inputs, fw_compiler=_fw, bw_compiler=_bw, decompositions=decomps
            )

        compiled_ind = torch.compile(model, dynamic=True, backend=_ind_decomp_backend)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_ind = compiled_ind(_make_batch(2, 20, seed=200), return_aux=False)
        (out_ind.h_i.sum() + out_ind.J_ij.sum() + out_ind.indel_logits.sum()).backward()
        bf16_scatters = [op for op, dt in ind_bw_ops if dt == torch.bfloat16]
        self.assertEqual(bf16_scatters, [], msg=f"Unexpected bf16 scatter/index ops after Inductor decomp: {ind_bw_ops}")

    def test_regime_aware_w_potts_wt_with_msa_mixed_batch_and_parity(self) -> None:
        """v1.1 regime-aware WT loss weighting applies exact per-sample weights in mixed batches and matches None bit-for-bit."""
        from dataclasses import replace

        from vep_train.features import collate_vep_batch
        from vep_train.losses import VepLossWeights, compute_vep_losses
        from vep_train.model import VepModelConfig, VepPottsGnn, potts_conditional_logits

        with self.assertRaises(ValueError):
            VepLossWeights(w_potts_wt_with_msa=-0.1)
        with self.assertRaises(ValueError):
            VepLossWeights(w_potts_wt_with_msa=float("nan"))

        torch.manual_seed(2026)
        cfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16, dropout=0.0)
        gcfg = DualGraphConfig.for_k(k_neighbors=16)
        model = VepPottsGnn(cfg)
        model.eval()

        with tempfile.TemporaryDirectory() as td:
            root = self._build_synthetic_corpus_dir(Path(td), [0, 0, 0])
            with PvvshdCorpus(root) as corpus:
                s0 = replace(corpus[0], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=1))
                s1 = replace(corpus[1], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=2))
                s2 = replace(corpus[2], coord_n_ca_c_o_f32=_make_helix_coords(36, seed=3))

                c_dual = build_compact_sample_numpy(s0, is_training=False, forced_regime=ModalityRegime.DUAL_3D_MSA, graph_cfg=gcfg)
                c_3d = build_compact_sample_numpy(s1, is_training=False, forced_regime=ModalityRegime.STRUCT_3D_ONLY, graph_cfg=gcfg)
                c_msa = build_compact_sample_numpy(s2, is_training=False, forced_regime=ModalityRegime.MSA_ONLY, graph_cfg=gcfg)
                # Make c_3d shorter (24 residues) to exercise padding alongside 36-aa samples
                c_3d_short = replace(
                    c_3d,
                    seq_len=24,
                    base_node_feat=c_3d.base_node_feat[:24],
                    coord_n_ca_c_o=c_3d.coord_n_ca_c_o[:24],
                    coord_mask=c_3d.coord_mask[:24],
                    nbr_idx=np.minimum(c_3d.nbr_idx[:24], 23),
                    edge_mask=(c_3d.edge_mask[:24] & (c_3d.nbr_idx[:24] < 24)),
                    has_3d_edge=(c_3d.has_3d_edge[:24] & (c_3d.nbr_idx[:24] < 24)),
                    rev_edge_slot=compute_reciprocal_edge_slots(
                        np.minimum(c_3d.nbr_idx[:24], 23),
                        (c_3d.edge_mask[:24] & (c_3d.nbr_idx[:24] < 24)),
                    ),
                    apc_mi_val=c_3d.apc_mi_val[:24],
                    aa_u8=c_3d.aa_u8[:24],
                    homolog_aa_u8=c_3d.homolog_aa_u8[:, :24],
                    deep_aa_target=c_3d.deep_aa_target[:24],
                    deep_msa_valid=c_3d.deep_msa_valid[:24],
                    aux_site_flags=c_3d.aux_site_flags[:24],
                    aux_cont=c_3d.aux_cont[:24],
                    pvtopo_target=c_3d.pvtopo_target[:24],
                    phylo_kingdom_rate=c_3d.phylo_kingdom_rate[:24],
                )
                batch = collate_vep_batch([c_dual, c_3d_short, c_msa])
                del s0, s1, s2

        # 1. Bit-for-bit parity when w_potts_wt_with_msa is None vs equal to w_potts_wt
        outputs = model(batch, return_aux=True)
        w_default = VepLossWeights()
        w_eq = VepLossWeights(w_potts_wt=1.0, w_potts_wt_with_msa=1.0)
        b_def = compute_vep_losses(outputs, batch, w_default)
        b_eq = compute_vep_losses(outputs, batch, w_eq)
        self.assertEqual(float(b_def.total.item()), float(b_eq.total.item()))
        self.assertEqual(float(b_def.potts_wt_nll.item()), float(b_eq.potts_wt_nll.item()))

        # 2. Exact analytical per-sample weighting in mixed (DUAL + 3D-only + MSA-only) batch
        w_wt_only_base = VepLossWeights(
            w_potts_wt=1.0, w_potts_wt_with_msa=None,
            w_potts_homolog=0.0, w_deep_kl=0.0, w_indel=0.0, w_j_l2=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0,
            w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        w_wt_only_msa = VepLossWeights(
            w_potts_wt=1.0, w_potts_wt_with_msa=0.25,
            w_potts_homolog=0.0, w_deep_kl=0.0, w_indel=0.0, w_j_l2=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0,
            w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        b_base = compute_vep_losses(outputs, batch, w_wt_only_base)
        b_msa = compute_vep_losses(outputs, batch, w_wt_only_msa)

        # Unweighted logged potts_wt_nll MUST remain identical for metrics.jsonl comparability
        self.assertEqual(float(b_base.potts_wt_nll.item()), float(b_msa.potts_wt_nll.item()))

        # Reference hand calculation per sample
        wt_cond = potts_conditional_logits(outputs.h_i, outputs.J_ij, batch["nbr_idx"], batch["edge_mask"], batch["aa_u8"])
        log_p = torch.nn.functional.log_softmax(wt_cond, dim=-1)
        valid = batch["res_mask"] & (batch["aa_u8"] >= 0) & (batch["aa_u8"] < NUM_AA_CHANNELS)
        safe_aa = torch.where(valid, batch["aa_u8"], torch.zeros_like(batch["aa_u8"]))
        nll = -torch.gather(log_p, dim=-1, index=safe_aa.unsqueeze(-1)).squeeze(-1) * valid.float()
        per_sample_nll_sum = nll.sum(dim=1)  # [3]: dual, 3d_only, msa_only
        total_cnt = float(valid.float().sum().item())
        expected_weighted = float(
            (0.25 * per_sample_nll_sum[0] + 1.0 * per_sample_nll_sum[1] + 0.25 * per_sample_nll_sum[2]).item()
        ) / total_cnt
        self.assertAlmostEqual(float(b_msa.total.item()), expected_weighted, places=6)
        self.assertLess(float(b_msa.total.item()), float(b_base.total.item()))

        # 3. w_potts_wt_with_msa=0.0 zeroes WT gradients on DUAL & MSA_ONLY while preserving STRUCT_3D_ONLY grads
        h_leaf = outputs.h_i.detach().clone().requires_grad_(True)
        j_leaf = outputs.J_ij.detach().clone().requires_grad_(True)
        out_leaf = replace(outputs, h_i=h_leaf, J_ij=j_leaf)
        w_zero_msa = VepLossWeights(
            w_potts_wt=1.0, w_potts_wt_with_msa=0.0,
            w_potts_homolog=0.0, w_deep_kl=0.0, w_indel=0.0, w_j_l2=0.0,
            w_aux_interface=0.0, w_aux_func_sites=0.0, w_aux_dynamics=0.0,
            w_aux_pvtopo=0.0, w_aux_phylo_rate=0.0,
        )
        b_z = compute_vep_losses(out_leaf, batch, w_zero_msa)
        b_z.total.backward()
        assert h_leaf.grad is not None
        self.assertEqual(float(h_leaf.grad[0].abs().max().item()), 0.0)  # DUAL_3D_MSA -> 0 grad
        self.assertGreater(float(h_leaf.grad[1, :24].abs().max().item()), 0.0)  # STRUCT_3D_ONLY -> non-zero grad
        self.assertEqual(float(h_leaf.grad[2].abs().max().item()), 0.0)  # MSA_ONLY -> 0 grad

    def test_select_metric_homolog_plus_kl_and_composite_with_eval_every(self) -> None:
        """v1.1 --select-metric (homolog_plus_kl & composite) works across --eval-every 2 and selects best.pt cleanly."""
        from vep_train.evaluate import EvalMode
        from vep_train.losses import VepLossWeights
        from vep_train.model import VepModelConfig
        from vep_train.train import (
            VepTrainConfig,
            compute_selection_metric,
            load_validated_metrics_jsonl,
            train_vep_model,
        )

        # Pure helper formula verification
        fake_eval = {
            "cohort_counts": {"bimodal_3d_and_msa": 2},
            "bimodal_regimes": {
                "3d_plus_msa": {"wt_nll": 1.2, "homolog_nll": 2.0, "deep_msa_kl": 0.8},
                "3d_only": None,
                "msa_only": None,
            },
            "unimodal_strata": {},
        }
        self.assertAlmostEqual(compute_selection_metric(fake_eval, "dual_wt_nll"), 1.2, places=6)
        self.assertAlmostEqual(compute_selection_metric(fake_eval, "homolog_plus_kl"), 2.8, places=6)
        self.assertAlmostEqual(compute_selection_metric(fake_eval, "composite"), 0.5 * 2.0 + 0.5 * 0.8 + 0.25 * 1.2, places=6)
        with self.assertRaises(ValueError):
            VepTrainConfig(select_metric="invalid_metric")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard_dir = self._build_synthetic_corpus_dir(root / "shards", [0, 0, 0, 0, 1, 1])
            mcfg = VepModelConfig.for_hidden_dim(32, num_layers=1, k_neighbors=16)

            for metric_name in ("homolog_plus_kl", "composite"):
                out_dir = root / f"run_{metric_name}"
                tcfg = VepTrainConfig(
                    val_fold=1,
                    epochs=4,
                    lr=1e-3,
                    lr_min=1e-4,
                    warmup_steps=2,
                    ema_decay=0.9,
                    amp="none",
                    num_workers=0,
                    seed=61,
                    eval_every=2,  # ep 1=full, ep 2=full (2%2==0), ep 3=fast_dual_only, ep 4=full (final)
                    select_metric=metric_name,
                    batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
                    dropout_cfg=ModalityDropoutConfig(msa_col_mask_prob=0.25, shallow_shell_drop_prob=0.5),
                    loss_weights=VepLossWeights(w_potts_wt=1.0, w_potts_wt_with_msa=0.25),
                )
                res = train_vep_model(
                    shards_dir=shard_dir,
                    out_dir=out_dir,
                    model_cfg=mcfg,
                    train_cfg=tcfg,
                    device=torch.device("cpu"),
                )
                self.assertEqual(res["epochs_completed"], 4)
                self.assertEqual(res["select_metric_name"], metric_name)
                self.assertTrue((out_dir / "best.pt").is_file())
                rows = load_validated_metrics_jsonl(out_dir / "metrics.jsonl")
                self.assertEqual(
                    [r["eval_mode"] for r in rows],
                    [
                        EvalMode.FULL_3_REGIME.value,
                        EvalMode.FULL_3_REGIME.value,
                        EvalMode.FAST_DUAL_ONLY.value,
                        EvalMode.FULL_3_REGIME.value,
                    ],
                )

                running_best = float("inf")
                best_ep = -1
                for row in rows:
                    self.assertEqual(row["select_metric_name"], metric_name)
                    dual = row["eval"]["bimodal_regimes"]["3d_plus_msa"]
                    if metric_name == "homolog_plus_kl":
                        expected_v = float(dual["homolog_nll"]) + float(dual["deep_msa_kl"])
                    else:
                        expected_v = 0.5 * float(dual["homolog_nll"]) + 0.5 * float(dual["deep_msa_kl"]) + 0.25 * float(dual["wt_nll"])
                    self.assertAlmostEqual(float(row["val_metric_value"]), expected_v, places=6)
                    self.assertAlmostEqual(float(row["val_metric_nll"]), expected_v, places=6)
                    if expected_v < running_best:
                        running_best = expected_v
                        best_ep = int(row["epoch"])
                        self.assertTrue(bool(row["is_best"]))
                    else:
                        self.assertFalse(bool(row["is_best"]))
                    self.assertAlmostEqual(float(row["best_val_nll"]), running_best, places=6)

                best_ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
                self.assertEqual(int(best_ckpt["epoch"]), best_ep)
                self.assertEqual(best_ckpt["select_metric_name"], metric_name)
                self.assertAlmostEqual(float(best_ckpt["best_val_nll"]), running_best, places=6)

            # Verify resuming into a different select_metric resets best_val_nll cleanly
            tcfg_switch = VepTrainConfig(
                val_fold=1,
                epochs=5,
                lr=1e-3,
                lr_min=1e-4,
                warmup_steps=2,
                ema_decay=0.9,
                amp="none",
                num_workers=0,
                seed=61,
                eval_every=2,
                select_metric="dual_wt_nll",
                batch=TokenBatchConfig(max_tokens=256, max_batch_size=4, eval_max_tokens=256),
            )
            res_sw = train_vep_model(
                shards_dir=shard_dir,
                out_dir=root / "run_composite",
                model_cfg=mcfg,
                train_cfg=tcfg_switch,
                device=torch.device("cpu"),
                resume_path=root / "run_composite" / "last.pt",
            )
            self.assertEqual(res_sw["epochs_completed"], 5)
            rows_sw = load_validated_metrics_jsonl(root / "run_composite" / "metrics.jsonl")
            self.assertEqual(rows_sw[-1]["select_metric_name"], "dual_wt_nll")
            self.assertTrue(bool(rows_sw[-1]["is_best"]))


if __name__ == "__main__":
    unittest.main()
