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
            "vep_train.verify_shards, vep_train.export_pvvep; "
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


if __name__ == "__main__":
    unittest.main()
