# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for v2 deterministic 1D biophysics, A1-V2 global context, anti-circularity slab dropout, and Gold269 aux cleavage."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from topo_train.biophys_1d import (
    BIOPHYS_1D_CHANNEL_NAMES,
    EISENBERG_1984_21,
    HESSA_C0,
    HESSA_COS_100_19,
    HESSA_DG_19_MCAL,
    HESSA_LEN_CORR_19_MCAL,
    HESSA_SIN_100_19,
    KYTE_DOOLITTLE_21,
    compute_biophys_1d_features,
)
from topo_train.constants import (
    ArchKind,
    BIOPHYS_1D_CHANNELS,
    CoarseTaxonomy,
    CrfState,
    FEATURE_DIM_V1,
    FEATURE_DIM_V1_BIOPHYS,
    FEATURE_DIM_V2,
    FEATURE_DIM_V2_BIOPHYS,
    FeatureConfig,
    LabelSourceTier,
    ModalityRegime,
    PVTSHD_V2_MAGIC,
    PVTSHD_V2_VERSION,
    PresenceFlags,
    SLICE_3D,
    SLICE_3D_SLAB_CONF_V2,
    SLICE_3D_SLAB_V2,
    SLICE_3D_V2,
    SLICE_TAX,
    SLICE_TAX_V2,
    STRUCT_3D_CHANNELS_V2,
    TopoProteinClass,
)
from topo_train.crf import CrfGrammar
from topo_train.dataset import (
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    SamplerConfig,
    TopoShardCorpus,
    build_protein_feature_array,
    collate_protein_batch,
)
from topo_train.evaluate import evaluate_checkpoint_full, load_checkpoint
from topo_train.models import (
    V1_A1_L400_MFLOPS,
    build_model,
    compute_gold_cleavage_aux_loss,
    compute_model_flops_and_budget,
)
from topo_train.train import TrainConfig, _parse_args, build_train_config_from_args, train_candidate

from topo_train.tests.test_dataset import _write_synthetic_shard_dir

_AA_TO_IDX = {ch: idx for idx, ch in enumerate("ACDEFGHIKLMNPQRSTVWYX")}


def _encode_seq(seq: str) -> np.ndarray:
    return np.array([_AA_TO_IDX[ch] for ch in seq], dtype=np.uint8)


class TestV2Biophys1D(unittest.TestCase):
    def test_hessa_2007_exact_reference_oracle_and_aromatic_flank_effect(self) -> None:
        # 1. Exact poly-Leu (favorable membrane insertion dG < 0) vs poly-Asp (unfavorable dG > 0)
        poly_l = _encode_seq("L" * 19)
        poly_d = _encode_seq("D" * 19)
        f_l = compute_biophys_1d_features(poly_l)
        f_d = compute_biophys_1d_features(poly_d)

        # Verify exact match to direct pvault-core Hessa L=19 formula at center i=9
        vals_l = np.array([HESSA_DG_19_MCAL[k, _AA_TO_IDX["L"]] for k in range(19)], dtype=np.float64)
        dg_l = (
            vals_l.sum()
            + HESSA_C0 * math.hypot(float(vals_l @ HESSA_SIN_100_19), float(vals_l @ HESSA_COS_100_19))
            + HESSA_LEN_CORR_19_MCAL
        ) * 1.0e-3
        self.assertLess(dg_l, -7.0)
        self.assertAlmostEqual(float(f_l[9, 0]), math.tanh(-dg_l / 5.0), places=5)
        self.assertGreater(float(f_l[9, 0]), 0.85)
        self.assertLess(float(f_d[9, 0]), -0.95)

        # 2. Aromatic Trp flanking (k=0,18 favorable) vs Trp buried in bilayer center (k=9 penalized)
        w_flank = compute_biophys_1d_features(_encode_seq("W" + "L" * 17 + "W"))
        w_mid = compute_biophys_1d_features(_encode_seq("L" * 9 + "W" + "L" * 9))
        self.assertGreater(float(w_flank[9, 0]), float(w_mid[9, 0]))

        # 3. Unknown X (20) matches pvault-core X column and remains finite
        f_x = compute_biophys_1d_features(_encode_seq("X" * 19))
        self.assertTrue(bool(np.all(np.isfinite(f_x))))
        self.assertLess(float(f_x[9, 0]), 0.0)

    def test_kd_hydropathy_and_sp_cleavage_step_gradient(self) -> None:
        # Classic SP h-region (12x Leu) followed by hydrophilic mature chain (12x Asp)
        seq = _encode_seq("L" * 12 + "D" * 12)
        feats = compute_biophys_1d_features(seq)
        # Centered W=9 inside poly-L is +3.8 / 4.5
        self.assertAlmostEqual(float(feats[5, 1]), 3.8 / 4.5, places=5)
        # Centered W=9 inside poly-D is -3.5 / 4.5
        self.assertAlmostEqual(float(feats[18, 1]), -3.5 / 4.5, places=5)
        # Step gradient at exact h->mature boundary P1 (i=11): left=L (+3.8), right=D (-3.5) -> -7.3/9.0
        self.assertAlmostEqual(float(feats[11, 3]), (-3.5 - 3.8) / 9.0, places=5)
        # Last residue gradient is cleanly 0.0
        self.assertEqual(float(feats[-1, 3]), 0.0)

    def test_eisenberg_100_sod2_mts_and_180_beta_barrel_and_shift_invariance(self) -> None:
        # 1. Human SOD2 MTS verified directly against Eisenberg (1984) exact formula
        sod2_mts = "MLSRAVCGTSRQLAPVLGYLGSRQKHSLPD"
        aa_sod2 = _encode_seq(sod2_mts)
        feats_sod2 = compute_biophys_1d_features(aa_sod2)
        # Check center i=9 (window [2..17), length 15) against direct naive formula
        win = aa_sod2[2:17]
        h_win = EISENBERG_1984_21[win]
        angles = np.arange(15, dtype=np.float64) * (100.0 * math.pi / 180.0)
        mu_expected = math.hypot(float(np.sum(h_win * np.cos(angles))), float(np.sum(h_win * np.sin(angles)))) / 15.0
        self.assertAlmostEqual(float(feats_sod2[9, 4]), min(mu_expected / 1.5, 1.0), places=5)
        self.assertGreater(mu_expected, 0.35)

        # 2. Shift/offset invariance at large offset (L > 2000) proves period-18 prefix sum precision
        padded = _encode_seq("A" * 2003 + sod2_mts + "A" * 50)
        feats_pad = compute_biophys_1d_features(padded)
        self.assertAlmostEqual(float(feats_pad[2003 + 9, 4]), float(feats_sod2[9, 4]), places=5)

        # 3. 180 deg beta-strand alternating hydrophobic/polar moment vs uniform hydrophobic helix
        alt_beta = _encode_seq("LDIKVEFRLDIKVEFRL")
        unif_alpha = _encode_seq("LIVLIVLIVLIVLIVLI")
        f_beta = compute_biophys_1d_features(alt_beta)
        f_alpha = compute_biophys_1d_features(unif_alpha)
        self.assertGreater(float(f_beta[8, 5]), 0.70)
        self.assertLess(float(f_alpha[8, 5]), 0.15)

    def test_von_heijne_charge_windows_and_bidirectional_emas(self) -> None:
        # Positive inside N-flank (K/R) -> hydrophobic TM (L) -> acidic outside C-flank (D/E)
        seq = _encode_seq("K" * 25 + "L" * 20 + "D" * 25)
        feats = compute_biophys_1d_features(seq)
        # W=15 inside K-block is +1.0, inside D-block is -1.0
        self.assertAlmostEqual(float(feats[10, 6]), 1.0, places=5)
        self.assertAlmostEqual(float(feats[60, 6]), -1.0, places=5)
        # At TM midpoint (i=35): causal fwd EMA is strongly positive, anti-causal bwd EMA is strongly negative
        self.assertGreater(float(feats[35, 8]), 0.30)
        self.assertLess(float(feats[35, 9]), -0.30)
        self.assertGreater(float(feats[35, 10]), 0.40)
        self.assertLess(float(feats[35, 11]), -0.40)
        # Strict [-1, 1] bounds across all charge channels
        self.assertTrue(bool(np.all(feats[:, 6:12] >= -1.00001)))
        self.assertTrue(bool(np.all(feats[:, 6:12] <= 1.00001)))

    def test_sorting_cleavage_lipobox_tat_and_cterm_beta_motifs(self) -> None:
        # 1. mTP composition (R/S/L rich vs D/E rich)
        f_mtp = compute_biophys_1d_features(_encode_seq("MRSLRSLRSLRSLRSL"))
        f_acid = compute_biophys_1d_features(_encode_seq("EDEDEDEDEDEDEDED"))
        self.assertGreater(float(f_mtp[7, 12]), 0.85)
        self.assertLess(float(f_acid[7, 12]), -0.85)

        # 2. AXA exact cleavage + Proline P1' block + smooth von Heijne score
        # Seq: M-L-A-Q-A-A-E (at i=4: P3=A, P1=A, P1'=A -> AXA=1.0)
        f_axa = compute_biophys_1d_features(_encode_seq("MLAQAAE"))
        self.assertEqual(float(f_axa[4, 13]), 1.0)
        self.assertGreater(float(f_axa[4, 14]), 0.5)
        # Proline block at P1': M-L-A-Q-A-P-E (at i=4: P1'=P -> AXA=0.0, smooth score negative)
        f_pro = compute_biophys_1d_features(_encode_seq("MLAQAPE"))
        self.assertEqual(float(f_pro[4, 13]), 0.0)
        self.assertLess(float(f_pro[4, 14]), 0.0)

        # 3. Prokaryotic lipobox [LVI][ASTVI][GAS]C (e.g. L-A-G-C)
        f_lipo = compute_biophys_1d_features(_encode_seq("MMKLLAGCGG"))
        # L(4)-A(5)-G(6)-C(7)
        self.assertEqual(float(f_lipo[7, 15]), 1.0)
        self.assertEqual(float(f_lipo[4, 15]), 0.5)
        self.assertEqual(float(f_lipo[5, 15]), 0.5)
        self.assertEqual(float(f_lipo[6, 15]), 0.5)
        self.assertEqual(float(f_lipo[0, 15]), 0.0)

        # 4. Canonical obligate twin-arginine Tat: [ST]RRx[FLIVM] (1.0), RRx[FLIVM] (1.0), RR (0.5),
        #    and STRICT 0.0 negative control on single-arginine SRAL / TRIF!
        f_tat5 = compute_biophys_1d_features(_encode_seq("MSRRQFLKAA"))
        # S(1)-R(2)-R(3)-Q(4)-F(5) -> indices 1..6 = 1.0
        self.assertTrue(bool(np.all(f_tat5[1:6, 16] == 1.0)))
        self.assertEqual(float(f_tat5[0, 16]), 0.0)
        self.assertEqual(float(f_tat5[6, 16]), 0.0)

        f_tat4 = compute_biophys_1d_features(_encode_seq("MARRQVLKAA"))
        # R(2)-R(3)-Q(4)-V(5) -> indices 2..6 = 1.0 (A at 1 is not S/T)
        self.assertEqual(float(f_tat4[1, 16]), 0.0)
        self.assertTrue(bool(np.all(f_tat4[2:6, 16] == 1.0)))

        f_rr = compute_biophys_1d_features(_encode_seq("MAARRDDAA"))
        # R(3)-R(4)-D(5)-D(6) -> no hydrophobic at +3, so only 0.5 at 3,4
        self.assertEqual(float(f_rr[3, 16]), 0.5)
        self.assertEqual(float(f_rr[4, 16]), 0.5)
        self.assertEqual(float(f_rr[5, 16]), 0.0)

        # Single-arginine negative controls MUST be strictly 0.0 everywhere
        f_single_r = compute_biophys_1d_features(_encode_seq("MSRALGTRIFQ"))
        self.assertEqual(float(f_single_r[:, 16].max()), 0.0)

        # 5. C-terminal BAM beta-signal: active strictly on pos_from_c < 15, length-invariant
        f_omp = compute_biophys_1d_features(_encode_seq("A" * 50 + "GYRF"))
        self.assertEqual(float(f_omp[:39, 17].max()), 0.0)
        self.assertGreater(float(f_omp[39, 17]), 0.5)  # has Y-R-F ([YWFL]-X-[YWFL])
        self.assertTrue(bool(np.all(f_omp[39:, 17] == f_omp[39, 17])))

        # Non-aromatic C-terminus gets 0.0
        f_sol = compute_biophys_1d_features(_encode_seq("A" * 40))
        self.assertEqual(float(f_sol[:, 17].max()), 0.0)

    def test_short_empty_and_invalid_aa_bounds(self) -> None:
        empty = compute_biophys_1d_features(np.empty(0, dtype=np.uint8))
        self.assertEqual(empty.shape, (0, BIOPHYS_1D_CHANNELS))
        for seq_len in (1, 2, 5, 18, 19, 400):
            aa = np.arange(seq_len, dtype=np.uint8) % 21
            feats = compute_biophys_1d_features(aa)
            self.assertEqual(feats.shape, (seq_len, BIOPHYS_1D_CHANNELS))
            self.assertEqual(feats.dtype, np.float32)
            self.assertTrue(bool(np.all(np.isfinite(feats))))
            self.assertTrue(bool(np.all(feats >= -1.0001)))
            self.assertTrue(bool(np.all(feats <= 1.0001)))
        with self.assertRaises(ValueError):
            compute_biophys_1d_features(np.array([0, 21], dtype=np.uint8))


class TestV2ArchDropoutAndAuxCleavage(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.grammar = CrfGrammar.canonical()

    def test_a1_v2_compute_budget_padding_invariance_and_bf16_grads(self) -> None:
        model_v1 = build_model(ArchKind.A1, self.grammar, in_channels=FEATURE_DIM_V1, dropout=0.0)
        b_v1 = compute_model_flops_and_budget(model_v1, seq_len=400)
        self.assertAlmostEqual(b_v1.mflops_k1, V1_A1_L400_MFLOPS, places=3)
        self.assertAlmostEqual(b_v1.flops_ratio_vs_v1_a1, 1.0, places=4)

        model_v2 = build_model(
            ArchKind.A1_V2,
            self.grammar,
            in_channels=FEATURE_DIM_V2_BIOPHYS,
            dropout=0.0,
            use_aux_cleavage_head=True,
        )
        b_v2 = compute_model_flops_and_budget(model_v2, seq_len=400)
        # Strict <= 1.15x FLOP budget (target ~1.033x), 0 aux inference FLOPs
        self.assertLessEqual(b_v2.flops_ratio_vs_v1_a1, 1.15)
        self.assertEqual(b_v2.aux_only_params, 129)
        model_v2_no_aux = build_model(
            ArchKind.A1_V2,
            self.grammar,
            in_channels=FEATURE_DIM_V2_BIOPHYS,
            dropout=0.0,
            use_aux_cleavage_head=False,
        )
        b_v2_no_aux = compute_model_flops_and_budget(model_v2_no_aux, seq_len=400)
        self.assertEqual(b_v2.mflops_k1, b_v2_no_aux.mflops_k1)
        self.assertEqual(b_v2.inference_params, b_v2_no_aux.inference_params)

        # Variable-length batch padding equivalence: batch([seqA]) == batch([seqA, seqB_padded])[:len(seqA)]
        model_v2.eval()
        # Perturb global_ctx fc2 weights away from zero init so global pooling is strictly active!
        with torch.no_grad():
            for blk in model_v2.backbone.blocks:  # type: ignore[union-attr]
                if blk.global_ctx is not None:
                    blk.global_ctx.fc2.weight.fill_(0.05)
                    blk.global_ctx.fc2.bias.fill_(0.02)

        seq_a = torch.randn(1, 37, FEATURE_DIM_V2_BIOPHYS)
        seq_b = torch.randn(1, 145, FEATURE_DIM_V2_BIOPHYS)
        batch_ab = torch.zeros(2, 145, FEATURE_DIM_V2_BIOPHYS)
        batch_ab[0, :37, :] = seq_a[0]
        batch_ab[0, 37:, :] = 999.0  # adversarial garbage in padding slots
        batch_ab[1, :145, :] = seq_b[0]

        with torch.no_grad():
            e_a = model_v2.emit(seq_a, torch.tensor([37], dtype=torch.int64))
            e_ab = model_v2.emit(batch_ab, torch.tensor([37, 145], dtype=torch.int64))
            max_diff = float((e_a[0] - e_ab[0, :37, :]).abs().max().item())
            self.assertLess(max_diff, 1.0e-5, f"A1-V2 leaked padding into valid residues: {max_diff}")

        # L = 1 edge case & bfloat16 AMP forward+backward finiteness
        model_v2.train()
        x1 = torch.randn(1, 1, FEATURE_DIM_V2_BIOPHYS)
        l1 = torch.tensor([1], dtype=torch.int64)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            em1, aux1 = model_v2.emit_with_aux(x1, l1)
        self.assertEqual(tuple(em1.shape), (1, 1, 13))
        self.assertIsNotNone(aux1)
        assert aux1 is not None
        self.assertTrue(bool(torch.isfinite(em1).all().item()))
        self.assertTrue(bool(torch.isfinite(aux1).all().item()))

    def test_gold_cleavage_aux_loss_zero_on_silver_and_trains_on_gold(self) -> None:
        logits = torch.randn(3, 50, requires_grad=True)
        lengths = torch.tensor([30, 40, 50], dtype=torch.int64)
        weights = torch.tensor([1.0, 0.7, 0.35], dtype=torch.float32)

        # Empty gold batch -> exact 0.0 scalar, finite zero gradients
        no_gold = torch.tensor([-1, -1, -1], dtype=torch.int64)
        loss_empty = compute_gold_cleavage_aux_loss(logits, no_gold, lengths, weights)
        self.assertEqual(float(loss_empty.item()), 0.0)
        loss_empty.backward()
        assert logits.grad is not None
        self.assertEqual(float(logits.grad.abs().sum().item()), 0.0)

        # Only row 0 has gold target (pos 19); rows 1 and 2 are silver (-1) -> zero grad on rows 1 & 2,
        # and zero grad on padding positions >= 30 of row 0!
        logits2 = torch.randn(3, 50, requires_grad=True)
        gold_only_row0 = torch.tensor([19, -1, -1], dtype=torch.int64)
        loss_g = compute_gold_cleavage_aux_loss(logits2, gold_only_row0, lengths, weights)
        self.assertGreater(float(loss_g.item()), 0.0)
        self.assertTrue(bool(torch.isfinite(loss_g).item()))
        loss_g.backward()
        assert logits2.grad is not None
        self.assertGreater(float(logits2.grad[0, :30].abs().sum().item()), 0.0)
        self.assertEqual(float(logits2.grad[0, 30:].abs().sum().item()), 0.0)
        self.assertEqual(float(logits2.grad[1:].abs().sum().item()), 0.0)

    def test_slab_dropout_slice_aliasing_guard_and_v2_roundtrip(self) -> None:
        specs = [
            {
                "acc": "P20001",
                "seq_len": 40,
                "seq_hash64": 9001,
                "cluster_id": 500,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "coarse_tax": CoarseTaxonomy.BAC,
                "cv_fold": 1,
                "slab_orientation_score": 25.0,
            },
            {
                "acc": "P20002",
                "seq_len": 45,
                "seq_hash64": 9002,
                "cluster_id": 501,
                "primary_class": TopoProteinClass.SEC_SPI,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "cv_fold": 1,
                "presence_flags": int(
                    PresenceFlags.HAS_SEC_SPI
                    | PresenceFlags.HAS_EXACT_CLEAVAGE
                    | PresenceFlags.HAS_GOLD269_CLEAVAGE
                ),
                "cleavage_pos": 20,
                "label_masks": [1 << int(CrfState.SEC_SPI)] * 20 + [1 << int(CrfState.OUTSIDE)] * 25,
            },
            {
                "acc": "P20003",
                "seq_len": 35,
                "seq_hash64": 9003,
                "cluster_id": 502,
                "primary_class": TopoProteinClass.MTP,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "cv_fold": 1,
                "presence_flags": int(
                    PresenceFlags.HAS_MTP
                    | PresenceFlags.HAS_EXACT_CLEAVAGE
                    | PresenceFlags.HAS_GOLD269_CLEAVAGE
                ),
                "cleavage_pos": 18,
                "label_masks": [1 << int(CrfState.MTP)] * 18 + [1 << int(CrfState.INSIDE)] * 17,
            },
            {
                "acc": "P20006",
                "seq_len": 38,
                "seq_hash64": 9006,
                "cluster_id": 505,
                "primary_class": TopoProteinClass.MTP,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "cv_fold": 1,
                "presence_flags": int(
                    PresenceFlags.HAS_MTP
                    | PresenceFlags.HAS_EXACT_CLEAVAGE
                    | PresenceFlags.HAS_GOLD269_CLEAVAGE
                ),
                "cleavage_pos": 21,
                "label_masks": [1 << int(CrfState.MTP)] * 21 + [1 << int(CrfState.INSIDE)] * 17,
            },
            {
                "acc": "P20004",
                "seq_len": 36,
                "seq_hash64": 9004,
                "cluster_id": 503,
                "primary_class": TopoProteinClass.GLOBULAR,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "cv_fold": 0,
            },
            {
                "acc": "P20005",
                "seq_len": 42,
                "seq_hash64": 9005,
                "cluster_id": 504,
                "primary_class": TopoProteinClass.SEC_SPI,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "cv_fold": 0,
                "presence_flags": int(
                    PresenceFlags.HAS_SEC_SPI
                    | PresenceFlags.HAS_EXACT_CLEAVAGE
                    | PresenceFlags.HAS_GOLD269_CLEAVAGE
                ),
                "cleavage_pos": 19,
                "label_masks": [1 << int(CrfState.SEC_SPI)] * 19 + [1 << int(CrfState.OUTSIDE)] * 23,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shard_dir = d / "shards_v2"
            _write_synthetic_shard_dir(
                shard_dir,
                specs,
                format_magic=PVTSHD_V2_MAGIC,
                format_version=PVTSHD_V2_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V2,
            )
            with TopoShardCorpus(shard_dir, verify_sha256=True) as corpus:
                ref_silver = corpus.refs[0]
                ref_gold = corpus.refs[1]

                # 1. CRITICAL SLICE-ALIASING GUARD: PVTSHD02 with use_slab_channels=False (59-dim)
                #    MUST preserve SLICE_TAX ([50..54)) even when p_drop_slab=1.0,
                #    silver_slab_mask_slab_conf_prob=1.0, AND mask_slab_channels=True!
                cfg_no_slab = FeatureConfig(use_slab_channels=False, use_biophys_1d=False)
                drop_all_slab = ModalityDropoutConfig(
                    p_drop_msa=0.0,
                    p_drop_3d=0.0,
                    p_span_mask_3d=0.0,
                    p_nterm_mask_3d=0.0,
                    p_drop_tax=0.0,
                    p_drop_slab=1.0,
                    silver_slab_mask_slab_conf_prob=1.0,
                )
                f_59, _ = build_protein_feature_array(
                    corpus,
                    ref_silver,
                    dropout_cfg=drop_all_slab,
                    rng=np.random.default_rng(1),
                    feature_cfg=cfg_no_slab,
                    mask_slab_channels=True,
                )
                self.assertEqual(f_59.shape, (40, FEATURE_DIM_V1))
                # BAC == 2 -> column SLICE_TAX.start + 2 == 52 MUST stay 1.0!
                self.assertTrue(bool(np.all(f_59[:, SLICE_TAX.start + int(CoarseTaxonomy.BAC)] == 1.0)))
                self.assertEqual(float(f_59[:, SLICE_3D].max()), 1.0)

                # 2. Full v2 (81-dim) with p_drop_slab=1.0 zeros ch6..9 while preserving ch0..5 and SLICE_TAX_V2
                cfg_v2_bio = FeatureConfig(use_slab_channels=True, use_biophys_1d=True)
                f_drop_slab, _ = build_protein_feature_array(
                    corpus,
                    ref_silver,
                    dropout_cfg=ModalityDropoutConfig(
                        p_drop_msa=0.0, p_drop_3d=0.0, p_span_mask_3d=0.0, p_drop_tax=0.0, p_drop_slab=1.0
                    ),
                    rng=np.random.default_rng(2),
                    feature_cfg=cfg_v2_bio,
                )
                self.assertEqual(f_drop_slab.shape, (40, FEATURE_DIM_V2_BIOPHYS))
                self.assertEqual(float(np.abs(f_drop_slab[:, SLICE_3D_SLAB_V2]).max()), 0.0)
                self.assertEqual(float(f_drop_slab[:, SLICE_3D].max()), 1.0)
                self.assertTrue(bool(np.all(f_drop_slab[:, SLICE_TAX_V2.start + int(CoarseTaxonomy.BAC)] == 1.0)))

                # 3. silver_slab_mask_slab_conf_prob=1.0 masks ch8..9 on SilverSlab3d ONLY (keeps ch6..7,
                #    and leaves Gold269 ch8..9 untouched!)
                drop_silver_conf = ModalityDropoutConfig(
                    p_drop_msa=0.0,
                    p_drop_3d=0.0,
                    p_span_mask_3d=0.0,
                    p_drop_tax=0.0,
                    p_drop_slab=0.0,
                    silver_slab_mask_slab_conf_prob=1.0,
                )
                f_silv_masked, _ = build_protein_feature_array(
                    corpus,
                    ref_silver,
                    dropout_cfg=drop_silver_conf,
                    rng=np.random.default_rng(3),
                    feature_cfg=cfg_v2_bio,
                )
                self.assertEqual(float(np.abs(f_silv_masked[:, SLICE_3D_SLAB_CONF_V2]).max()), 0.0)
                self.assertGreater(float(np.abs(f_silv_masked[:, SLICE_3D_SLAB_V2.start]).max()), 0.1)

                f_gold_intact, _ = build_protein_feature_array(
                    corpus,
                    ref_gold,
                    dropout_cfg=drop_silver_conf,
                    rng=np.random.default_rng(4),
                    feature_cfg=cfg_v2_bio,
                )
                self.assertAlmostEqual(float(f_gold_intact[0, SLICE_3D_SLAB_CONF_V2.start]), 0.75, places=5)

                # 4. Batch collation sets gold_cleavage_targets = cleavage_pos - 1 for Gold269 only
                batch = collate_protein_batch(
                    corpus,
                    [ref_silver, ref_gold],
                    regime=ModalityRegime.SEQ_1D_MSA_3D,
                    feature_cfg=cfg_v2_bio,
                )
                self.assertEqual(tuple(batch.features.shape), (2, 45, FEATURE_DIM_V2_BIOPHYS))
                self.assertEqual(batch.gold_cleavage_targets.tolist(), [-1, 19])

                # 5. mtp_quota_boost increases mTP sampling quota strictly
                tr_refs, _ = corpus.split_train_val(val_fold=0, recompute_transitive_folds=True)
                s_base = ClusterBalancedEpochSampler(tr_refs, SamplerConfig(epoch_samples=100), seed=42)
                s_boost = ClusterBalancedEpochSampler(
                    tr_refs, SamplerConfig(epoch_samples=100, mtp_quota_boost=2.5), seed=42
                )
                self.assertGreater(
                    s_boost.class_quotas[int(TopoProteinClass.MTP)],
                    s_base.class_quotas[int(TopoProteinClass.MTP)],
                )

            # 6. Full end-to-end CLI parse + train + evaluate + no-slab-ch diagnostic + Gold269 cleavage
            out_dir = d / "run_v2"
            args = _parse_args(
                [
                    "--shards-dir",
                    str(shard_dir),
                    "--out-dir",
                    str(out_dir),
                    "--arch",
                    "A1-V2",
                    "--use-biophys-1d",
                    "--p-drop-slab",
                    "0.50",
                    "--silver-slab-mask-slab-conf-prob",
                    "0.75",
                    "--aux-cleavage-weight",
                    "0.05",
                    "--mtp-boost",
                    "1.2",
                    "--dilations",
                    "1,2,4,8,16,48",
                    "--max-epochs",
                    "2",
                    "--min-epochs",
                    "2",
                    "--epoch-samples",
                    "6",
                    "--ema-decay",
                    "0.99",
                    "--threads",
                    "2",
                    "--no-bf16",
                ]
            )
            cfg = build_train_config_from_args(args)
            self.assertEqual(cfg.arch, ArchKind.A1_V2)
            self.assertEqual(cfg.dilations, (1, 2, 4, 8, 16, 48))
            self.assertTrue(cfg.feature_config.use_biophys_1d)
            self.assertTrue(cfg.feature_config.use_slab_channels)

            summary = train_candidate(shard_dir, out_dir, cfg, verify_sha256=True)
            self.assertEqual(summary["in_channels"], FEATURE_DIM_V2_BIOPHYS)
            self.assertLessEqual(summary["compute_budget"]["flops_ratio_vs_v1_a1"], 1.15)

            loaded, raw_ckpt = load_checkpoint(out_dir / "best.pt")
            self.assertEqual(loaded.arch, ArchKind.A1_V2)
            self.assertEqual(loaded.in_channels, FEATURE_DIM_V2_BIOPHYS)
            self.assertEqual(loaded.dilations, (1, 2, 4, 8, 16, 48))
            self.assertEqual(raw_ckpt["in_channels"], FEATURE_DIM_V2_BIOPHYS)

            eval_report = evaluate_checkpoint_full(
                out_dir / "best.pt",
                shard_dir,
                val_fold=0,
                threads=2,
                eval_int8=False,
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            self.assertIsNotNone(eval_report["diagnostic_no_slab_ch"])
            self.assertIn("cleavage_gold269", eval_report["fp32_regimes"]["1D+MSA+3D"]["all"])
            self.assertEqual(
                eval_report["fp32_regimes"]["1D+MSA+3D"]["all"]["cleavage_gold269"]["Sec/SPI"]["true_pos"],
                1,
            )

    def test_pvtshd01_trained_checkpoint_normalizes_feature_config_and_evals_on_pvtshd02(self) -> None:
        specs = [
            {
                "acc": "P30001",
                "seq_len": 32,
                "seq_hash64": 9101,
                "cluster_id": 601,
                "primary_class": TopoProteinClass.GLOBULAR,
                "cv_fold": 1,
            },
            {
                "acc": "P30002",
                "seq_len": 36,
                "seq_hash64": 9102,
                "cluster_id": 602,
                "primary_class": TopoProteinClass.GLOBULAR,
                "cv_fold": 0,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            v1_dir = d / "shards_v1"
            v2_dir = d / "shards_v2"
            run_dir = d / "run_v1"
            _write_synthetic_shard_dir(v1_dir, specs)
            _write_synthetic_shard_dir(
                v2_dir,
                specs,
                format_magic=PVTSHD_V2_MAGIC,
                format_version=PVTSHD_V2_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V2,
            )
            cfg = TrainConfig(
                arch=ArchKind.A1,
                max_epochs=1,
                min_epochs=1,
                threads=2,
                use_bf16=False,
                sampler=SamplerConfig(epoch_samples=2),
            )
            summary = train_candidate(v1_dir, run_dir, cfg, verify_sha256=True, recompute_transitive_folds=False)
            self.assertEqual(summary["in_channels"], FEATURE_DIM_V1)
            self.assertFalse(summary["feature_config"]["use_slab_channels"])
            loaded, raw_ckpt = load_checkpoint(run_dir / "best.pt")
            self.assertEqual(loaded.in_channels, FEATURE_DIM_V1)
            self.assertFalse(raw_ckpt["feature_config"]["use_slab_channels"])
            # Cross-corpus evaluation of the 59-ch PVTSHD01 checkpoint on PVTSHD02 shards MUST succeed cleanly
            eval_v2 = evaluate_checkpoint_full(
                run_dir / "best.pt",
                v2_dir,
                val_fold=0,
                threads=2,
                eval_int8=False,
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            self.assertEqual(eval_v2["in_channels"], FEATURE_DIM_V1)
            self.assertIsNone(eval_v2["diagnostic_no_slab_ch"])


if __name__ == "__main__":
    unittest.main()
