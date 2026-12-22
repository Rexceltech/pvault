# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic unit tests for Stage 2 EMA, min-epochs, N-term 3D masking, filters, and CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from topo_train.constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    SLICE_3D,
    ArchKind,
    ClassLossWeights,
    CoarseTaxonomy,
    CrfState,
    LabelSourceTier,
    ModalityRegime,
    PresenceFlags,
    TierLossWeights,
    TopoProteinClass,
)
from topo_train.crf import CrfGrammar
from topo_train.dataset import (
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    ProteinIndexRef,
    SamplerConfig,
    TopoShardCorpus,
    TrainFilterConfig,
    build_protein_feature_array,
    collate_protein_batch,
    filter_train_refs,
)
from topo_train.evaluate import load_checkpoint
from topo_train.metrics import EvaluatedSample, evaluate_stratified
from topo_train.models import build_model, compute_nterm_orientation_aux_loss
from topo_train.tests.test_dataset import _write_synthetic_shard_dir
from topo_train.train import (
    ModelEma,
    TrainConfig,
    _parse_args,
    build_train_config_from_args,
    train_candidate,
)


class TestStage2Controls(unittest.TestCase):
    def test_ema_exact_math_swap_and_exception_safe_restore(self) -> None:
        torch.manual_seed(7)
        model = build_model(ArchKind.A1, CrfGrammar.canonical(), dropout=0.0)
        with self.assertRaises(ValueError):
            ModelEma(model, decay=0.0)
        with self.assertRaises(ValueError):
            ModelEma(model, decay=1.0)
        with self.assertRaises(ValueError):
            ModelEma(model, decay=float("nan"))

        decay = 0.995
        ema = ModelEma(model, decay=decay)
        param_name = "backbone.head.bias"
        p0 = dict(model.named_parameters())[param_name].detach().clone()

        # Step 1: mutate parameter to known value and verify exact warmup-ramped EMA formula
        p1 = p0 + 2.0
        with torch.no_grad():
            dict(model.named_parameters())[param_name].copy_(p1)
        ema.update(model)
        d1 = min(decay, 2.0 / 11.0)
        expected_1 = d1 * p0 + (1.0 - d1) * p1
        self.assertTrue(torch.allclose(ema.shadow[param_name], expected_1, atol=1e-6))

        # Step 2: second update
        p2 = p0 - 1.5
        with torch.no_grad():
            dict(model.named_parameters())[param_name].copy_(p2)
        ema.update(model)
        d2 = min(decay, 3.0 / 12.0)
        expected_2 = d2 * expected_1 + (1.0 - d2) * p2
        self.assertTrue(torch.allclose(ema.shadow[param_name], expected_2, atol=1e-6))
        self.assertEqual(ema.num_updates, 2)

        # Normal apply_to swaps EMA weights in and restores live weights on exit
        with ema.apply_to(model):
            swapped = dict(model.named_parameters())[param_name].detach().clone()
            self.assertTrue(torch.allclose(swapped, expected_2, atol=1e-6))
        restored = dict(model.named_parameters())[param_name].detach().clone()
        self.assertTrue(torch.allclose(restored, p2, atol=1e-6))

        # Exception inside apply_to still restores live weights cleanly
        with self.assertRaisesRegex(RuntimeError, "simulated eval failure"), ema.apply_to(model):
            raise RuntimeError("simulated eval failure")
        restored_after_err = dict(model.named_parameters())[param_name].detach().clone()
        self.assertTrue(torch.allclose(restored_after_err, p2, atol=1e-6))

    def test_dedicated_nterm_3d_prefix_masking_and_eval_invariance(self) -> None:
        specs = [
            {
                "acc": "P10001",
                "seq_len": 120,
                "seq_hash64": 2001,
                "cluster_id": 100,
                "primary_class": TopoProteinClass.GLOBULAR,
                "cv_fold": 1,
            },
            {
                "acc": "P10002",
                "seq_len": 2,
                "seq_hash64": 2002,
                "cluster_id": 101,
                "primary_class": TopoProteinClass.GLOBULAR,
                "cv_fold": 1,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_synthetic_shard_dir(d, specs)
            with TopoShardCorpus(d, verify_sha256=True) as corpus:
                ref_long = corpus.refs[0]
                ref_short = corpus.refs[1]

                # p_nterm_mask_3d=1.0, p_span_mask_3d=0.0 -> strictly masks 0..width (width in [10, 60])
                cfg = ModalityDropoutConfig(
                    p_drop_msa=0.0,
                    p_drop_3d=0.0,
                    p_span_mask_3d=0.0,
                    p_nterm_mask_3d=1.0,
                    p_drop_tax=0.0,
                )
                rng = np.random.default_rng(123)
                widths: set[int] = set()
                for _ in range(25):
                    feats, _mask = build_protein_feature_array(corpus, ref_long, dropout_cfg=cfg, rng=rng)
                    s3d = feats[:, SLICE_3D]
                    has3d = s3d[:, 5]
                    zero_idx = np.flatnonzero(has3d == 0.0)
                    one_idx = np.flatnonzero(has3d == 1.0)
                    self.assertGreater(zero_idx.size, 0)
                    self.assertGreater(one_idx.size, 0)
                    # Masked region must be exact contiguous prefix 0..k with all 6 channels zeroed
                    k = int(zero_idx.size)
                    self.assertTrue(np.array_equal(zero_idx, np.arange(k)))
                    self.assertGreaterEqual(k, 10)
                    self.assertLessEqual(k, 60)
                    self.assertEqual(float(np.abs(s3d[:k]).max()), 0.0)
                    self.assertEqual(float(s3d[k:, 5].min()), 1.0)
                    widths.add(k)
                self.assertGreater(len(widths), 1)

                # Short sequence (seq_len == 2) is a safe no-op leaving 3D finite & intact
                feats_short, _mask2 = build_protein_feature_array(corpus, ref_short, dropout_cfg=cfg, rng=rng)
                self.assertEqual(float(feats_short[:, SLICE_3D][:, 5].min()), 1.0)

                # Eval regime ignores random dropout_cfg completely
                feats_eval, _mask3 = build_protein_feature_array(
                    corpus, ref_long, regime=ModalityRegime.SEQ_1D_3D, dropout_cfg=cfg, rng=rng
                )
                self.assertEqual(float(feats_eval[:, SLICE_3D][:, 5].min()), 1.0)
                del _mask, _mask2, _mask3

        # Invalid dropout probability fails fast
        with self.assertRaises(ValueError):
            ModalityDropoutConfig(p_nterm_mask_3d=1.2)
        with self.assertRaises(ValueError):
            ModalityDropoutConfig(p_drop_3d=-0.1)

    def test_train_only_filtering_preserves_val_denominator_and_class_weights(self) -> None:
        specs = [
            # Val fold 0: borderline SilverSlab3d AlphaTM (13.0), SilverLipoboxMotif, SilverTatSprot -> MUST stay in val!
            {
                "acc": "V_SLAB_LOW",
                "seq_len": 40,
                "seq_hash64": 3001,
                "cluster_id": 201,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "slab_orientation_score": 13.0,
                "cv_fold": 0,
            },
            {
                "acc": "V_LIPO",
                "seq_len": 40,
                "seq_hash64": 3002,
                "cluster_id": 202,
                "primary_class": TopoProteinClass.SEC_SPII,
                "label_tier": LabelSourceTier.SILVER_LIPOBOX_MOTIF,
                "cv_fold": 0,
            },
            {
                "acc": "V_TAT",
                "seq_len": 40,
                "seq_hash64": 3003,
                "cluster_id": 203,
                "primary_class": TopoProteinClass.TAT,
                "label_tier": LabelSourceTier.SILVER_TAT_SPROT,
                "cv_fold": 0,
            },
            # Train folds 1..4: mix of low/high AlphaTM slab, curated AlphaTM (energy 0), BetaOMP slab (14.0), Lipobox, Tat, Globular
            {
                "acc": "T_SLAB_LOW",
                "seq_len": 40,
                "seq_hash64": 3004,
                "cluster_id": 204,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "slab_orientation_score": 13.5,
                "cv_fold": 1,
            },
            {
                "acc": "T_SLAB_HIGH",
                "seq_len": 40,
                "seq_hash64": 3005,
                "cluster_id": 205,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "slab_orientation_score": 18.0,
                "cv_fold": 1,
            },
            {
                "acc": "T_CUR_ALPHA",
                "seq_len": 40,
                "seq_hash64": 3006,
                "cluster_id": 206,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.GOLD_269,
                "slab_orientation_score": 0.0,
                "cv_fold": 2,
            },
            {
                "acc": "T_BETA_SLAB",
                "seq_len": 40,
                "seq_hash64": 3007,
                "cluster_id": 207,
                "primary_class": TopoProteinClass.BETA_OMP,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "slab_orientation_score": 14.0,
                "cv_fold": 2,
            },
            {
                "acc": "T_LIPO",
                "seq_len": 40,
                "seq_hash64": 3008,
                "cluster_id": 208,
                "primary_class": TopoProteinClass.SEC_SPII,
                "label_tier": LabelSourceTier.SILVER_LIPOBOX_MOTIF,
                "cv_fold": 3,
            },
            {
                "acc": "T_TAT",
                "seq_len": 40,
                "seq_hash64": 3009,
                "cluster_id": 209,
                "primary_class": TopoProteinClass.TAT,
                "label_tier": LabelSourceTier.SILVER_TAT_SPROT,
                "cv_fold": 3,
            },
            {
                "acc": "T_GLOB",
                "seq_len": 40,
                "seq_hash64": 3010,
                "cluster_id": 210,
                "primary_class": TopoProteinClass.GLOBULAR,
                "label_tier": LabelSourceTier.GOLD_269,
                "cv_fold": 4,
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_synthetic_shard_dir(d, specs)
            with TopoShardCorpus(d, verify_sha256=True) as corpus:
                train_refs, val_refs = corpus.split_train_val(val_fold=0, recompute_transitive_folds=False)
                self.assertEqual(len(val_refs), 3)
                self.assertEqual(len(train_refs), 7)

                fcfg = TrainFilterConfig(
                    min_alpha_slab_score=16.0,
                    excluded_tiers=frozenset(
                        {LabelSourceTier.SILVER_LIPOBOX_MOTIF, LabelSourceTier.SILVER_TAT_SPROT}
                    ),
                )
                kept, stats = filter_train_refs(train_refs, fcfg)
                kept_accs = {corpus.shards[r.shard_idx].accession(r.rec_idx) for r in kept}
                # Drops T_SLAB_LOW, T_LIPO, T_TAT; keeps T_SLAB_HIGH, T_CUR_ALPHA, T_BETA_SLAB, T_GLOB
                self.assertEqual(kept_accs, {"T_SLAB_HIGH", "T_CUR_ALPHA", "T_BETA_SLAB", "T_GLOB"})
                self.assertEqual(stats["dropped_alpha_slab_score"], 1)
                self.assertEqual(stats["dropped_by_tier"]["SilverLipoboxMotif"], 1)
                self.assertEqual(stats["dropped_by_tier"]["SilverTatSprot"], 1)
                # Val denominator untouched
                self.assertEqual(len(val_refs), 3)

                # Fail-closed when filter removes all training records
                with self.assertRaises(ValueError):
                    filter_train_refs(
                        [r for r in train_refs if r.label_tier == int(LabelSourceTier.SILVER_TAT_SPROT)],
                        TrainFilterConfig(excluded_tiers=frozenset({LabelSourceTier.SILVER_TAT_SPROT})),
                    )

                # Multiplicative tier_weight * class_weight in collate_protein_batch
                batch = collate_protein_batch(
                    corpus,
                    kept,
                    tier_weights_cfg=TierLossWeights(silver_slab_3d=0.20),
                    class_weights_cfg=ClassLossWeights(globular=1.50, beta_omp=1.40),
                )
                expected_by_acc = {
                    "T_SLAB_HIGH": 0.20 * 1.0,
                    "T_CUR_ALPHA": 1.0 * 1.0,
                    "T_BETA_SLAB": 0.20 * 1.40,
                    "T_GLOB": 1.0 * 1.50,
                }
                for ref, w_tensor in zip(batch.refs, batch.tier_weights, strict=True):
                    acc = corpus.shards[ref.shard_idx].accession(ref.rec_idx)
                    self.assertAlmostEqual(float(w_tensor.item()), expected_by_acc[acc], places=5)

                # Sampler quota boost scales BetaOMP quota monotonically while keeping exact epoch_samples
                s_base = ClusterBalancedEpochSampler(kept, config=SamplerConfig(epoch_samples=100), seed=42)
                s_boost = ClusterBalancedEpochSampler(
                    kept, config=SamplerConfig(epoch_samples=100, beta_omp_quota_boost=2.5), seed=42
                )
                self.assertEqual(sum(s_base.class_quotas.values()), 100)
                self.assertEqual(sum(s_boost.class_quotas.values()), 100)
                self.assertGreater(
                    s_boost.class_quotas[int(TopoProteinClass.BETA_OMP)],
                    s_base.class_quotas[int(TopoProteinClass.BETA_OMP)],
                )

    def test_gold_and_non_rule_stratum_in_evaluate_stratified(self) -> None:
        grammar = CrfGrammar.canonical()
        masks_inside = np.full(20, 1 << int(CrfState.INSIDE), dtype=np.uint16)
        path_inside = [int(CrfState.INSIDE)] * 20
        samples = [
            EvaluatedSample(
                ProteinIndexRef(0, 0, 20, int(TopoProteinClass.GLOBULAR), int(LabelSourceTier.GOLD_269), 1, 0, 0, 0, 1, (1, 1)),
                masks_inside,
                path_inside,
            ),
            EvaluatedSample(
                ProteinIndexRef(0, 1, 20, int(TopoProteinClass.SEC_SPII), int(LabelSourceTier.SILVER_NON_RULE), 2, 0, 0, 0, 2, (1, 2)),
                masks_inside,
                path_inside,
            ),
            EvaluatedSample(
                ProteinIndexRef(0, 2, 20, int(TopoProteinClass.SEC_SPII), int(LabelSourceTier.SILVER_LIPOBOX_MOTIF), 2, 0, 0, 0, 3, (1, 3)),
                masks_inside,
                path_inside,
            ),
            EvaluatedSample(
                ProteinIndexRef(0, 3, 20, int(TopoProteinClass.ALPHA_TM), int(LabelSourceTier.SILVER_SLAB_3D), 1, 0, 0, 0, 4, (1, 4)),
                masks_inside,
                path_inside,
            ),
        ]
        strat = evaluate_stratified(samples, grammar)
        self.assertEqual(strat["all"]["n_proteins"], 4)
        self.assertEqual(strat["swissprot_curated"]["n_proteins"], 3)
        self.assertEqual(strat["gold_and_non_rule"]["n_proteins"], 2)

    def test_cli_wiring_min_epochs_gate_and_ema_checkpoint_roundtrip(self) -> None:
        args = _parse_args(
            [
                "--shards-dir",
                "shards",
                "--out-dir",
                "out",
                "--arch",
                "A1",
                "--max-epochs",
                "30",
                "--min-epochs",
                "20",
                "--patience",
                "8",
                "--ema-decay",
                "0.995",
                "--p-drop-3d",
                "0.65",
                "--p-drop-msa",
                "0.45",
                "--p-nterm-mask-3d",
                "0.30",
                "--silver-slab-weight",
                "0.20",
                "--min-alpha-slab-score",
                "16.0",
                "--globular-weight",
                "1.50",
                "--beta-omp-boost",
                "1.30",
                "--beta-omp-weight",
                "1.40",
                "--tat-boost",
                "1.20",
                "--tat-weight",
                "1.25",
                "--exclude-silver-lipobox",
                "--exclude-silver-tat",
            ]
        )
        cfg = build_train_config_from_args(args)
        self.assertEqual(cfg.min_epochs, 20)
        self.assertAlmostEqual(cfg.ema_decay, 0.995)
        self.assertAlmostEqual(cfg.modality_dropout.p_drop_3d, 0.65)
        self.assertAlmostEqual(cfg.modality_dropout.p_drop_msa, 0.45)
        self.assertAlmostEqual(cfg.modality_dropout.p_nterm_mask_3d, 0.30)
        self.assertAlmostEqual(cfg.tier_weights.silver_slab_3d, 0.20)
        self.assertAlmostEqual(cfg.class_weights.globular, 1.50)
        self.assertAlmostEqual(cfg.class_weights.beta_omp, 1.40)
        self.assertAlmostEqual(cfg.class_weights.tat, 1.25)
        self.assertAlmostEqual(cfg.sampler.beta_omp_quota_boost, 1.30)
        self.assertAlmostEqual(cfg.sampler.tat_quota_boost, 1.20)
        self.assertAlmostEqual(cfg.train_filter.min_alpha_slab_score, 16.0)
        self.assertEqual(
            cfg.train_filter.excluded_tiers,
            frozenset({LabelSourceTier.SILVER_LIPOBOX_MOTIF, LabelSourceTier.SILVER_TAT_SPROT}),
        )

        # Micro end-to-end training smoke: patience=1 with min_epochs=3 must complete >= 3 epochs
        specs = [
            {
                "acc": f"P{i:04d}",
                "seq_len": 24,
                "seq_hash64": 5000 + i,
                "cluster_id": 500 + i,
                "primary_class": TopoProteinClass.GLOBULAR if i % 2 == 0 else TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.GOLD_269 if i % 2 == 0 else LabelSourceTier.SILVER_SLAB_3D,
                "slab_orientation_score": 18.0 if i % 2 == 1 else 0.0,
                "cv_fold": 0 if i < 2 else (i % 4) + 1,
            }
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shards_dir = d / "shards"
            out_dir = d / "out"
            _write_synthetic_shard_dir(shards_dir, specs)
            smoke_cfg = TrainConfig(
                arch=ArchKind.A1,
                val_fold=0,
                max_epochs=4,
                min_epochs=3,
                warmup_epochs=1,
                patience=1,
                ema_decay=0.99,
                threads=1,
                use_bf16=False,
                sampler=SamplerConfig(epoch_samples=4, max_batch_size=4),
                modality_dropout=ModalityDropoutConfig(p_nterm_mask_3d=0.30),
                class_weights=ClassLossWeights(globular=1.35),
                train_filter=TrainFilterConfig(min_alpha_slab_score=16.0),
            )
            summary = train_candidate(
                shards_dir=shards_dir,
                out_dir=out_dir,
                cfg=smoke_cfg,
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            self.assertGreaterEqual(summary["epochs_completed"], 3)
            self.assertEqual(summary["val_proteins"], 2)
            self.assertGreater(summary["ema_steps"], 0)
            model_loaded, ckpt = load_checkpoint(out_dir / "best.pt")
            self.assertEqual(model_loaded.arch, ArchKind.A1)
            self.assertAlmostEqual(float(ckpt["ema_decay"]), 0.99)
            self.assertGreater(int(ckpt["ema_steps"]), 0)

    def test_v3_euk_balance_sampler_weights_nterm_aux_loss_and_ckpt_roundtrip(self) -> None:
        # 1. CLI defaults for v3 controls
        args_default = _parse_args(
            ["--shards-dir", "/tmp/s", "--out-dir", "/tmp/o", "--arch", "A1"]
        )
        cfg_default = build_train_config_from_args(args_default)
        self.assertEqual(cfg_default.min_tm_duration_aa, PVTOPO_DEFAULT_MIN_TM_DURATION_AA)
        self.assertTrue(cfg_default.mask_silver_slab_non_tm)
        self.assertAlmostEqual(cfg_default.euk_tm_orientation_weight, 1.5)
        self.assertAlmostEqual(cfg_default.nterm_orientation_aux_weight, 0.25)
        self.assertAlmostEqual(cfg_default.sampler.euk_oriented_alpha_tm_cluster_boost, 2.0)
        self.assertAlmostEqual(cfg_default.sampler.beta_omp_curated_cluster_boost, 3.0)
        self.assertAlmostEqual(cfg_default.sampler.tat_curated_cluster_boost, 2.0)

        # 2. ClusterBalancedEpochSampler deterministically boosts eukaryotic oriented AlphaTM,
        # curated BetaOMP, and curated Tat clusters
        orient_flag = int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)
        refs = [
            ProteinIndexRef(0, 0, 40, int(TopoProteinClass.ALPHA_TM), int(LabelSourceTier.GOLD_269), int(CoarseTaxonomy.EUK), 1, orient_flag, 0, 1, (1, 1)),
            ProteinIndexRef(0, 1, 40, int(TopoProteinClass.ALPHA_TM), int(LabelSourceTier.SILVER_SLAB_3D), int(CoarseTaxonomy.BAC), 1, 0, 0, 2, (1, 2)),
            ProteinIndexRef(0, 2, 40, int(TopoProteinClass.BETA_OMP), int(LabelSourceTier.GOLD_269), int(CoarseTaxonomy.BAC), 1, 0, 0, 3, (1, 3)),
            ProteinIndexRef(0, 3, 40, int(TopoProteinClass.BETA_OMP), int(LabelSourceTier.SILVER_SLAB_3D), int(CoarseTaxonomy.BAC), 1, 0, 0, 4, (1, 4)),
            ProteinIndexRef(0, 4, 40, int(TopoProteinClass.TAT), int(LabelSourceTier.GOLD_269), int(CoarseTaxonomy.BAC), 1, 0, 0, 5, (1, 5)),
            ProteinIndexRef(0, 5, 40, int(TopoProteinClass.TAT), int(LabelSourceTier.SILVER_TAT_SPROT), int(CoarseTaxonomy.BAC), 1, 0, 0, 6, (1, 6)),
        ]
        sampler = ClusterBalancedEpochSampler(
            refs,
            config=SamplerConfig(
                epoch_samples=12,
                euk_oriented_alpha_tm_cluster_boost=4.0,
                euk_alpha_tm_cluster_boost=2.0,
                beta_omp_curated_cluster_boost=5.0,
                tat_curated_cluster_boost=3.0,
            ),
            seed=7,
        )
        # Cluster 0 (curated/euk/oriented) has strictly higher sampling probability than cluster 1
        self.assertGreater(
            float(sampler._class_cluster_weights[int(TopoProteinClass.ALPHA_TM)][0]),
            float(sampler._class_cluster_weights[int(TopoProteinClass.ALPHA_TM)][1]),
        )
        self.assertGreater(
            float(sampler._class_cluster_weights[int(TopoProteinClass.BETA_OMP)][0]),
            float(sampler._class_cluster_weights[int(TopoProteinClass.BETA_OMP)][1]),
        )
        self.assertGreater(
            float(sampler._class_cluster_weights[int(TopoProteinClass.TAT)][0]),
            float(sampler._class_cluster_weights[int(TopoProteinClass.TAT)][1]),
        )

        # 3. euk_tm_orientation_weight upweights ONLY eukaryotic oriented AlphaTM rows +
        # compute_nterm_orientation_aux_loss produces finite non-zero grad on oriented AlphaTM and 0.0 otherwise
        lmask_oriented = np.full((30,), 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        lmask_oriented[:10] = 1 << int(CrfState.INSIDE)
        lmask_oriented[10:22] = 1 << int(CrfState.ALPHA_TM_IN_TO_OUT)
        lmask_unoriented = np.full((30,), ALPHA_LOOP_MASK, dtype=np.uint16)
        lmask_unoriented[10:22] = ALPHA_TM_MASK
        specs = [
            {
                "acc": "EUK_ORIENT",
                "seq_len": 30,
                "seq_hash64": 7001,
                "cluster_id": 701,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "presence_flags": orient_flag,
                "label_masks": lmask_oriented,
                "cv_fold": 1,
            },
            {
                "acc": "BAC_ORIENT",
                "seq_len": 30,
                "seq_hash64": 7002,
                "cluster_id": 702,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.BAC,
                "presence_flags": orient_flag,
                "label_masks": lmask_oriented,
                "cv_fold": 1,
            },
            {
                "acc": "EUK_GLOB",
                "seq_len": 30,
                "seq_hash64": 7003,
                "cluster_id": 703,
                "primary_class": TopoProteinClass.GLOBULAR,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "presence_flags": 0,
                "cv_fold": 0,
            },
            {
                "acc": "EUK_UNOR",
                "seq_len": 30,
                "seq_hash64": 7004,
                "cluster_id": 704,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "coarse_tax": CoarseTaxonomy.EUK,
                "presence_flags": 0,
                "slab_orientation_score": 18.0,
                "label_masks": lmask_unoriented,
                "cv_fold": 1,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shards_dir = d / "shards_v3"
            out_dir = d / "out_v3"
            _write_synthetic_shard_dir(shards_dir, specs)
            with TopoShardCorpus(shards_dir, verify_sha256=True) as corpus:
                batch = collate_protein_batch(
                    corpus,
                    corpus.refs,
                    euk_tm_orientation_weight=2.5,
                    mask_silver_slab_non_tm=True,
                    min_tm_duration_aa=10,
                )
                self.assertAlmostEqual(float(batch.tier_weights[0].item()), 2.5, places=5)
                self.assertAlmostEqual(float(batch.tier_weights[1].item()), 1.0, places=5)
                self.assertAlmostEqual(float(batch.tier_weights[2].item()), 1.0, places=5)

                emit = torch.randn((4, 30, 13), dtype=torch.float32, requires_grad=True)
                aux = compute_nterm_orientation_aux_loss(
                    emit, batch.nterm_orient_targets, batch.tier_weights
                )
                self.assertGreater(float(aux.item()), 0.0)
                aux.backward()  # type: ignore[no-untyped-call]
                assert emit.grad is not None
                self.assertGreater(float(emit.grad[0, :10, :2].abs().sum().item()), 0.0)
                self.assertEqual(float(emit.grad[2].abs().sum().item()), 0.0)
                self.assertEqual(float(emit.grad[3].abs().sum().item()), 0.0)

                # Batch with ZERO oriented rows yields exact 0.0 loss and finite 0.0 grad
                emit_glob = torch.randn((1, 30, 13), dtype=torch.float32, requires_grad=True)
                aux_zero = compute_nterm_orientation_aux_loss(
                    emit_glob, batch.nterm_orient_targets[2:3], batch.tier_weights[2:3]
                )
                self.assertEqual(float(aux_zero.item()), 0.0)
                aux_zero.backward()  # type: ignore[no-untyped-call]
                assert emit_glob.grad is not None
                self.assertEqual(float(emit_glob.grad.abs().sum().item()), 0.0)

            # 4. Checkpoint roundtrip preserves min_tm_duration_aa=10
            train_candidate(
                shards_dir=shards_dir,
                out_dir=out_dir,
                cfg=TrainConfig(
                    arch=ArchKind.A1,
                    val_fold=0,
                    max_epochs=1,
                    min_epochs=1,
                    warmup_epochs=0,
                    patience=1,
                    threads=1,
                    use_bf16=False,
                    min_tm_duration_aa=10,
                    mask_silver_slab_non_tm=True,
                    euk_tm_orientation_weight=1.5,
                    nterm_orientation_aux_weight=0.25,
                    sampler=SamplerConfig(epoch_samples=3, max_batch_size=3),
                ),
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            loaded, ckpt = load_checkpoint(out_dir / "best.pt")
            self.assertEqual(loaded.min_tm_duration_aa, 10)
            self.assertEqual(int(ckpt["min_tm_duration_aa"]), 10)


if __name__ == "__main__":
    unittest.main()
