# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive unit & mathematical tests for PVTSHD03, 23-state Latent-CS CRF, LUPI aux heads, augment.py, ConvBiGRU, Fold-0 probes, and K=5 calibration."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from topo_train.augment import (
    HIS6_TEV_TAG_SEQ,
    V4_TRAIN_AUGMENT_CONFIG,
    AugmentConfig,
    RawProteinSample,
    apply_benign_mutation_jitter,
    apply_mature_core_crop,
    apply_nterm_msa_prefix_mask,
    apply_synthetic_nterm_tag,
    subsample_shallow_msa,
)
from topo_train.biophys_1d import AA_A, AA_G, AA_L, AA_P, AA_R, AA_S
from topo_train.constants import (
    ALL_SORTING_MASK,
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    COL_FLAGS_RESERVED_BIT7,
    FEATURE_DIM_V1,
    FEATURE_DIM_V4,
    IDX_HAS_MSA,
    MSA_PROFILE_CHANNELS,
    NUM_LATENT_CRF_STATES,
    PVTSHD_V3_MAGIC,
    PVTSHD_V3_VERSION,
    SLICE_TAX6,
    STATE_3DI_FLAG_SHIFT,
    STATE_3DI_IGNORE_INDEX,
    STRUCT_3D_CHANNELS_V3,
    ArchKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    FeatureConfig,
    LabelSourceTier,
    LatentCrfState,
    LineageTax6,
    ModalityRegime,
    PresenceFlags,
    TopoProteinClass,
    neff_to_confidence,
)
from topo_train.crf import (
    CrfGrammar,
    PartialLabelCrf,
    collapse_marginals_to_canon13,
    collapse_path_to_canon13,
    crf_class_log_partitions_from_potentials,
    expand_13state_mask_to_latent23,
    prepare_nll_label_masks,
    verify_mask_satisfiable_with_min_tm_duration,
)
from topo_train.dataset import (
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    ProteinIndexRef,
    SamplerConfig,
    TopoShardCorpus,
    build_protein_feature_array,
    extract_state3di_targets,
)
from topo_train.ensemble import (
    evaluate_5fold_oof,
    fit_ensemble_temperature_on_averaged_logits,
)
from topo_train.evaluate import evaluate_checkpoint_full, load_checkpoint
from topo_train.metrics import (
    EvaluatedSample,
    evaluate_predictions,
    evaluate_stratified,
    extract_predicted_cleavage,
    is_wt_spase_i_blocked,
)
from topo_train.models import (
    build_model,
    compute_lupi_aux_loss,
    compute_model_flops_and_budget,
    count_inference_parameters,
    count_parameters,
)
from topo_train.tests.test_dataset import _write_synthetic_shard_dir
from topo_train.train import TrainConfig, train_candidate


class TestPvtshd03Contract(unittest.TestCase):
    def test_pvtshd03_roundtrip_lineage_tax6_memprotmd_state3di_and_fail_closed(self) -> None:
        seq_len = 36
        # Encode State3Di-v2 targets 1..=20 in col_flags bits 2..=6 (0 = unknown/-100).
        col_flags = np.full(seq_len, int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL), dtype=np.uint8)
        for i in range(seq_len):
            s3di_plus1 = (i % 21)  # 0 => absent/-100, 1..=20 => 0..=19
            col_flags[i] |= np.uint8(s3di_plus1 << STATE_3DI_FLAG_SHIFT)

        specs = [
            {
                "acc": "MPMD01",
                "seq_len": seq_len,
                "seq_hash64": 50001,
                "cluster_id": 501,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.GOLD_MEMPROTMD,
                "coarse_tax": CoarseTaxonomy.BAC,
                "lineage_tax6": LineageTax6.BAC_GRAM_POS,
                "presence_flags": int(PresenceFlags.HAS_ALPHA_TM | PresenceFlags.HAS_MEMPROTMD_LABEL),
                "cv_fold": 0,
                "n_eff": 15.0,
                "col_flags_u8": col_flags,
            },
            {
                "acc": "PLAST02",
                "seq_len": seq_len,
                "seq_hash64": 50002,
                "cluster_id": 502,
                "primary_class": TopoProteinClass.CTP,
                "label_tier": LabelSourceTier.GOLD_269,
                "coarse_tax": CoarseTaxonomy.EUK,
                "lineage_tax6": LineageTax6.EUK_PLASTID,
                "presence_flags": int(PresenceFlags.HAS_CTP | PresenceFlags.HAS_EXACT_CLEAVAGE),
                "cleavage_pos": 18,
                "cv_fold": 1,
                "n_eff": 63.0,
                "col_flags_u8": col_flags,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_synthetic_shard_dir(
                d,
                specs,
                format_magic=PVTSHD_V3_MAGIC,
                format_version=PVTSHD_V3_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V3,
            )
            with TopoShardCorpus(d, verify_sha256=True, verify_section_crc32c=True) as corpus:
                self.assertEqual(corpus.format_version, PVTSHD_V3_VERSION)
                self.assertEqual(corpus.struct3d_channels, STRUCT_3D_CHANNELS_V3)
                r0, r1 = corpus.refs[0], corpus.refs[1]
                self.assertEqual(r0.label_tier, int(LabelSourceTier.GOLD_MEMPROTMD))
                self.assertNotEqual(r0.presence_flags & int(PresenceFlags.HAS_MEMPROTMD_LABEL), 0)
                self.assertEqual(r0.lineage_tax6, int(LineageTax6.BAC_GRAM_POS))
                self.assertEqual(r1.lineage_tax6, int(LineageTax6.EUK_PLASTID))

                # Reject use_slab_channels=True on PVTSHD03 fail-closed.
                with self.assertRaises(ValueError):
                    FeatureConfig(use_slab_channels=True).resolve_for_shard_channels(
                        corpus.struct3d_channels, format_version=corpus.format_version
                    )

                # 79-ch PVTOPO04 feature layout + continuous log2(1 + N_eff) / 6.0.
                cfg_v4 = FeatureConfig(
                    use_slab_channels=False,
                    use_biophys_1d=True,
                    use_lineage_tax6=True,
                    use_continuous_neff=True,
                )
                f0, _ = build_protein_feature_array(
                    corpus, r0, regime=ModalityRegime.SEQ_1D_MSA_3D, feature_cfg=cfg_v4
                )
                self.assertEqual(f0.shape, (seq_len, FEATURE_DIM_V4))
                self.assertAlmostEqual(float(f0[0, IDX_HAS_MSA]), math.log2(16.0) / 6.0, places=5)
                self.assertEqual(float(f0[0, SLICE_TAX6.start + int(LineageTax6.BAC_GRAM_POS)]), 1.0)
                self.assertEqual(float(f0[0, SLICE_TAX6].sum()), 1.0)

                f1, _ = build_protein_feature_array(
                    corpus, r1, regime=ModalityRegime.SEQ_1D_MSA_3D, feature_cfg=cfg_v4
                )
                self.assertAlmostEqual(float(f1[0, IDX_HAS_MSA]), 1.0, places=5)
                self.assertEqual(float(f1[0, SLICE_TAX6.start + int(LineageTax6.EUK_PLASTID)]), 1.0)

                # State3Di-v2 decoding from col_flags_u8 bits 2..=6.
                _, _, cf_view, _, _ = corpus.slice_protein_views(r0)
                s3di = extract_state3di_targets(cf_view)
                self.assertEqual(int(s3di[0]), STATE_3DI_IGNORE_INDEX)
                self.assertEqual(int(s3di[1]), 0)
                self.assertEqual(int(s3di[20]), 19)
                self.assertEqual(int(s3di[21]), STATE_3DI_IGNORE_INDEX)

                # GOLD_MEMPROTMD is included in gold_and_non_rule stratum & curated sampler boost.
                strat = evaluate_stratified(
                    [
                        EvaluatedSample(
                            ref=r0,
                            label_masks=np.full(seq_len, 1 << int(CrfState.INSIDE), dtype=np.uint16),
                            pred_path=[int(CrfState.INSIDE)] * seq_len,
                        )
                    ],
                    CrfGrammar.canonical(),
                )
                self.assertEqual(strat["gold_and_non_rule"]["n_proteins"], 1)

                # Sampler boosts GOLD_MEMPROTMD curated clusters alongside GOLD_269.
                sampler = ClusterBalancedEpochSampler(
                    [r0, r1], config=SamplerConfig(epoch_samples=10), seed=7
                )
                self.assertEqual(sum(sampler.class_quotas.values()), 10)

            # Fail-closed on PVTSHD03 col_flags state_3di_plus1 > 20.
            bad_flags_hi = np.full(seq_len, int(21 << STATE_3DI_FLAG_SHIFT), dtype=np.uint8)
            bad_spec = [dict(specs[0], col_flags_u8=bad_flags_hi)]
            d_bad1 = Path(td) / "bad_s3di"
            _write_synthetic_shard_dir(
                d_bad1,
                bad_spec,
                format_magic=PVTSHD_V3_MAGIC,
                format_version=PVTSHD_V3_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V3,
            )
            with self.assertRaises(ValueError), TopoShardCorpus(d_bad1, verify_sha256=True):
                pass

            # Fail-closed on PVTSHD03 col_flags bit 7 != 0.
            bad_flags_b7 = np.full(seq_len, COL_FLAGS_RESERVED_BIT7, dtype=np.uint8)
            bad_spec2 = [dict(specs[0], col_flags_u8=bad_flags_b7)]
            d_bad2 = Path(td) / "bad_bit7"
            _write_synthetic_shard_dir(
                d_bad2,
                bad_spec2,
                format_magic=PVTSHD_V3_MAGIC,
                format_version=PVTSHD_V3_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V3,
            )
            with self.assertRaises(ValueError), TopoShardCorpus(d_bad2, verify_sha256=True):
                pass

    def test_legacy_pvtshd01_lineage_tax6_fallback(self) -> None:
        specs = [
            {"acc": "U0", "seq_len": 20, "seq_hash64": 1, "cluster_id": 1, "primary_class": TopoProteinClass.GLOBULAR, "coarse_tax": CoarseTaxonomy.UNKNOWN, "cv_fold": 0},
            {"acc": "E1", "seq_len": 20, "seq_hash64": 2, "cluster_id": 2, "primary_class": TopoProteinClass.GLOBULAR, "coarse_tax": CoarseTaxonomy.EUK, "cv_fold": 0},
            {"acc": "B2", "seq_len": 20, "seq_hash64": 3, "cluster_id": 3, "primary_class": TopoProteinClass.GLOBULAR, "coarse_tax": CoarseTaxonomy.BAC, "cv_fold": 0},
            {"acc": "A3", "seq_len": 20, "seq_hash64": 4, "cluster_id": 4, "primary_class": TopoProteinClass.GLOBULAR, "coarse_tax": CoarseTaxonomy.ARC, "cv_fold": 0},
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_synthetic_shard_dir(d, specs)
            with TopoShardCorpus(d, verify_sha256=True) as corpus:
                self.assertEqual(corpus.refs[0].lineage_tax6, int(LineageTax6.UNKNOWN))
                self.assertEqual(corpus.refs[1].lineage_tax6, int(LineageTax6.EUK_NON_PLASTID))
                self.assertEqual(corpus.refs[2].lineage_tax6, int(LineageTax6.BAC_GRAM_NEG))
                self.assertEqual(corpus.refs[3].lineage_tax6, int(LineageTax6.ARC))


class TestLatent23Crf(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.g23 = CrfGrammar.latent23()
        self.g13 = CrfGrammar.canonical()

    def test_exact_8class_partition_identity_d1_and_d10(self) -> None:
        for d_min in (1, 10):
            crf = PartialLabelCrf(self.g23, min_tm_duration_aa=d_min)
            with torch.no_grad():
                crf.start_scores.uniform_(-0.4, 0.4)
                crf.end_scores.uniform_(-0.4, 0.4)
                crf.transitions.uniform_(-0.3, 0.5)
            rng = np.random.default_rng(200 + d_min)
            emit = torch.from_numpy(rng.normal(0.0, 0.5, size=(4, 24, NUM_LATENT_CRF_STATES)).astype(np.float32))
            lengths = torch.tensor([1, 6, 15, 24], dtype=torch.int64)

            log_z_all = crf.log_partition(emit, lengths)
            cls_lz, cls_valid = crf_class_log_partitions_from_potentials(
                emit,
                crf.start_scores,
                crf.end_scores,
                crf.transitions,
                lengths,
                self.g23,
                temperature=1.0,
                min_tm_duration_aa=d_min,
            )
            # LSE across valid classes MUST equal log_z_all identically (< 1e-4).
            for b in range(4):
                valid_vals = cls_lz[b, cls_valid[b]].numpy().astype(np.float64)
                m = float(valid_vals.max())
                lse = m + math.log(float(np.exp(valid_vals - m).sum()))
                self.assertLess(
                    abs(lse - float(log_z_all[b].item())),
                    1.0e-4,
                    f"8-class partition identity violated for D={d_min}, L={int(lengths[b])}",
                )

    def test_cs_strict_width_1_viterbi_collapse_and_gradient_fd(self) -> None:
        crf = PartialLabelCrf(self.g23, min_tm_duration_aa=1)
        with torch.no_grad():
            crf.start_scores.uniform_(-0.2, 0.2)
            crf.end_scores.uniform_(-0.2, 0.2)
            crf.transitions.uniform_(-0.2, 0.2)

        # Force Sec/SPI cleavage at exact 1-based position 18 (0-based cs_idx = 17).
        emit = torch.zeros((1, 30, NUM_LATENT_CRF_STATES), dtype=torch.float32)
        emit[0, 0:4, int(LatentCrfState.SP_N)] = 8.0
        emit[0, 4:12, int(LatentCrfState.SP_H)] = 8.0
        emit[0, 12:17, int(LatentCrfState.SP_C)] = 8.0
        emit[0, 17, int(LatentCrfState.SP_CS)] = 10.0
        emit[0, 18:, int(LatentCrfState.OUTSIDE)] = 8.0
        lengths = torch.tensor([30], dtype=torch.int64)

        raw_path = crf.viterbi_decode(emit, lengths)[0]
        self.assertTrue(self.g23.is_legal_path(raw_path))
        self.assertEqual(raw_path.count(int(LatentCrfState.SP_CS)), 1)
        self.assertEqual(raw_path[17], int(LatentCrfState.SP_CS))

        canon_path = collapse_path_to_canon13(raw_path, self.g23)
        self.assertTrue(self.g13.is_legal_path(canon_path))
        sort_st, cleave_end = extract_predicted_cleavage(canon_path)
        self.assertEqual(sort_st, CrfState.SEC_SPI)
        self.assertEqual(cleave_end, 18)

        # Verify collapsed 13-state marginals sum to 1.0 per residue.
        post23, _ = crf.marginal_posteriors(emit, lengths, temperature=1.0)
        post13 = collapse_marginals_to_canon13(post23, self.g23)
        self.assertEqual(tuple(post13.shape), (1, 30, 13))
        row_sums = post13[0].sum(dim=-1)
        self.assertLess(float((row_sums - 1.0).abs().max().item()), 1.0e-5)

        # Central finite-difference gradient check on 23-state partial-label NLL.
        m13 = np.full(12, 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        m13[:6] = 1 << int(CrfState.SEC_SPI)
        m23 = expand_13state_mask_to_latent23(
            m13,
            cleavage_pos=6,
            presence_flags=int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE),
            primary_class=int(TopoProteinClass.SEC_SPI),
        )
        rng = np.random.default_rng(777)
        e0 = torch.from_numpy(rng.normal(0.0, 0.35, size=(1, 12, NUM_LATENT_CRF_STATES)).astype(np.float32))
        m_t = torch.from_numpy(m23).unsqueeze(0)
        l_t = torch.tensor([12], dtype=torch.int64)
        w_t = torch.tensor([1.0], dtype=torch.float32)

        e_req = e0.clone().requires_grad_(True)
        loss = crf.weighted_loss(e_req, m_t, l_t, w_t)
        loss.backward()  # type: ignore[no-untyped-call]
        assert e_req.grad is not None and crf.transitions.grad is not None
        self.assertEqual(float(crf.transitions.grad[~crf.trans_allowed].abs().max().item()), 0.0)

        eps = 1.0e-3
        for t, s in [(0, int(LatentCrfState.SP_N)), (5, int(LatentCrfState.SP_CS)), (6, int(LatentCrfState.OUTSIDE))]:
            with torch.no_grad():
                ep = e0.clone()
                ep[0, t, s] += eps
                em = e0.clone()
                em[0, t, s] -= eps
                fd = float((crf.weighted_loss(ep, m_t, l_t, w_t) - crf.weighted_loss(em, m_t, l_t, w_t)).item()) / (2.0 * eps)
            self.assertAlmostEqual(float(e_req.grad[0, t, s].item()), fd, places=3)

    def test_expansion_exact_unknown_clamped_and_short_tm1_under_d10(self) -> None:
        # 1. Exact Sec/SPI cleavage_pos = 18 pins SP_CS strictly at index 17.
        m_sp = np.full(35, 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        m_sp[:18] = 1 << int(CrfState.SEC_SPI)
        e_sp = expand_13state_mask_to_latent23(
            m_sp,
            cleavage_pos=18,
            presence_flags=int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE),
            primary_class=int(TopoProteinClass.SEC_SPI),
        )
        self.assertEqual(int(e_sp[17]), 1 << int(LatentCrfState.SP_CS))
        self.assertEqual(int(e_sp[0]) & (1 << int(LatentCrfState.SP_CS)), 0)
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(e_sp, self.g23, 1))

        # 2. Unknown cleavage_pos == 0 allows all SP sub-states across prefix.
        e_unk = expand_13state_mask_to_latent23(
            m_sp,
            cleavage_pos=0,
            presence_flags=int(PresenceFlags.HAS_SEC_SPI),
            primary_class=int(TopoProteinClass.SEC_SPI),
        )
        self.assertNotEqual(int(e_unk[17]) & (1 << int(LatentCrfState.SP_CS)), 0)
        self.assertNotEqual(int(e_unk[10]) & (1 << int(LatentCrfState.SP_CS)), 0)
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(e_unk, self.g23, 1))

        # 3. Standalone unmarginalized prefix shorter than min_chain_len (3 < 4) fails closed.
        m_short = np.full(20, 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        m_short[:3] = 1 << int(CrfState.SEC_SPI)
        with self.assertRaises(ValueError):
            expand_13state_mask_to_latent23(
                m_short,
                cleavage_pos=3,
                presence_flags=int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE),
                primary_class=int(TopoProteinClass.SEC_SPI),
                widen_clamped_membrane_prefix=False,
            )

        # 4. Critical Round-2 case: AlphaTM exact-cleavage with cleavage_pos == first_tm_s0 and TM1_len (8) < D_min (10)!
        m_tm_short = np.full(40, ALPHA_LOOP_MASK, dtype=np.uint16)
        m_tm_short[:20] = 1 << int(CrfState.SEC_SPI)
        m_tm_short[20:28] = ALPHA_TM_MASK  # 8-aa TM1 starting right at cleavage_pos = 20 (< D_min = 10)
        prepared = prepare_nll_label_masks(
            m_tm_short,
            primary_class=int(TopoProteinClass.ALPHA_TM),
            cleavage_pos=20,
            presence_flags=int(
                PresenceFlags.HAS_ALPHA_TM | PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE
            ),
            grammar=self.g23,
            min_tm_duration_aa=10,
        )
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(prepared, self.g23, 10))
        crf10 = PartialLabelCrf(self.g23, min_tm_duration_aa=10)
        nll = crf10.per_sequence_nll(
            torch.zeros((1, 40, NUM_LATENT_CRF_STATES), dtype=torch.float32),
            torch.from_numpy(prepared).unsqueeze(0),
            torch.tensor([40], dtype=torch.int64),
        )
        self.assertTrue(bool(torch.isfinite(nll).all().item()))

        # 5. Clamped membrane+SP prefix (< min_chain_len = 4, e.g. first_tm_s0 = 2) succeeds via prepare_nll_label_masks.
        m_clamped = np.full(35, ALPHA_LOOP_MASK, dtype=np.uint16)
        m_clamped[:2] = 1 << int(CrfState.SEC_SPI)
        m_clamped[2:20] = ALPHA_TM_MASK
        prep_clamped = prepare_nll_label_masks(
            m_clamped,
            primary_class=int(TopoProteinClass.ALPHA_TM),
            cleavage_pos=18,
            presence_flags=int(
                PresenceFlags.HAS_ALPHA_TM | PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE
            ),
            grammar=self.g23,
            min_tm_duration_aa=10,
        )
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(prep_clamped, self.g23, 10))


class TestAugmentAndNeff(unittest.TestCase):
    def test_neff_to_confidence_monotone_and_exact(self) -> None:
        self.assertEqual(neff_to_confidence(0.0), 0.0)
        self.assertEqual(neff_to_confidence(-5.0), 0.0)
        self.assertAlmostEqual(neff_to_confidence(1.0), 1.0 / 6.0, places=6)
        self.assertAlmostEqual(neff_to_confidence(15.0), 4.0 / 6.0, places=6)
        self.assertAlmostEqual(neff_to_confidence(63.0), 1.0, places=6)
        self.assertEqual(neff_to_confidence(500.0), 1.0)
        vals = [neff_to_confidence(x) for x in (0.0, 1.0, 2.0, 5.0, 15.0, 31.0, 63.0)]
        self.assertTrue(all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)))

    def test_shallow_msa_unbiased_conditional_gap_prob_and_all_gap_fallback(self) -> None:
        # Verify E[gap_frac] for homolog draws equals g (NOT g/(1+g))!
        seq_len = 2000
        aa = np.full(seq_len, 20, dtype=np.uint8)  # Unknown X -> query counts as gap so all N draws test exact g.
        # Actually use canonical query AA and test homolog gap fraction analytically:
        # With query AA=0 (non-gap) and N=5 (4 homologs with P(GAP)=0.5), E[gap_frac] = (4 * 0.5) / 5 = 0.40!
        # Under the buggy g/(1+g) = 0.333 formula, E[gap_frac] would be (4 * 0.333) / 5 = 0.267!
        aa_canon = np.zeros(seq_len, dtype=np.uint8)
        msa = np.zeros((seq_len, MSA_PROFILE_CHANNELS), dtype=np.float32)
        msa[:, 0] = 0.5
        msa[:, 1] = 0.5
        msa[:, 20] = 0.5  # exact gap_frac g = 0.5
        msa[:, 21] = 0.231378
        has_msa = np.ones(seq_len, dtype=np.bool_)
        rng = np.random.default_rng(1234)

        out_msa, out_conf = subsample_shallow_msa(aa_canon, msa, has_msa, 5, rng)
        mean_gap = float(out_msa[:, 20].mean())
        self.assertAlmostEqual(mean_gap, 0.40, delta=0.02)
        self.assertAlmostEqual(float(out_conf[0]), neff_to_confidence(5.0), places=5)
        self.assertTrue(bool(np.all(np.isfinite(out_msa))))
        # Conditional non-gap AA freqs sum to 1.0 whenever gap_frac < 1.0.
        self.assertLess(float(np.abs(out_msa[:, :20].sum(axis=1) - 1.0).max()), 1.0e-5)

        # Exact all-gap fallback (aa_u8 == 20 and g == 1.0 => gap_frac = 1.0, norm_entropy = 1.0).
        msa_all_gap = np.zeros((4, MSA_PROFILE_CHANNELS), dtype=np.float32)
        msa_all_gap[:, 20] = 1.0
        out_g, _ = subsample_shallow_msa(
            aa[:4], msa_all_gap, np.ones(4, dtype=np.bool_), 3, np.random.default_rng(1)
        )
        self.assertEqual(float(out_g[:, :20].sum()), 0.0)
        self.assertEqual(float(out_g[:, 20].min()), 1.0)
        self.assertEqual(float(out_g[:, 21].min()), 1.0)

    def test_nterm_msa_mask_mature_crop_synthetic_tag_and_benign_jitter(self) -> None:
        rng = np.random.default_rng(99)
        seq_len = 120
        aa = np.full(seq_len, AA_L, dtype=np.uint8)
        msa = np.full((seq_len, MSA_PROFILE_CHANNELS), 0.05, dtype=np.float32)
        msa[:, 20] = 0.1
        msa[:, 21] = 0.5
        conf = np.full(seq_len, neff_to_confidence(20.0), dtype=np.float32)

        m_masked, c_masked = apply_nterm_msa_prefix_mask(aa, msa, conf, rng, min_width=5, max_width=30)
        self.assertTrue(bool(np.all(np.isfinite(m_masked))))
        self.assertTrue(bool(np.any(c_masked[:30] < conf[:30])))

        # Uncertain-cleavage (1..?, cleavage_pos == 0) sorting peptide MUST NEVER be sliced into by mature crop!
        uncertain_sp_masks = np.full(seq_len, 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        uncertain_sp_masks[:15] = 1 << int(CrfState.SEC_SPI)
        uncertain_sp_masks[15:70] = (1 << int(CrfState.SEC_SPI)) | (1 << int(CrfState.OUTSIDE))
        sample_unc = RawProteinSample(
            aa_u8=aa,
            label_mask_u16=uncertain_sp_masks,
            col_flags_u8=np.full(seq_len, int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL), dtype=np.uint8),
            msa_f32=msa,
            s3d_f32=np.ones((seq_len, 6), dtype=np.float32),
            n_eff=10.0,
            cleavage_pos=0,
            presence_flags=int(PresenceFlags.HAS_SEC_SPI),
            primary_class=int(TopoProteinClass.GLOBULAR),
        )
        cropped_unc = apply_mature_core_crop(sample_unc, rng, min_len=40)
        # Cropped fragment must contain ZERO ALL_SORTING_MASK bits!
        self.assertEqual(int(np.sum((cropped_unc.label_mask_u16 & np.uint16(ALL_SORTING_MASK)) != 0)), 0)
        self.assertEqual(cropped_unc.cleavage_pos, 0)

        # Synthetic His6-TEV tag on mature cytosolic Globular sets INSIDE masks and zeros col_flags (LUPI-safe).
        sample_glob = RawProteinSample(
            aa_u8=aa[:60],
            label_mask_u16=np.full(60, 1 << int(CrfState.INSIDE), dtype=np.uint16),
            col_flags_u8=np.full(60, int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL | (5 << STATE_3DI_FLAG_SHIFT)), dtype=np.uint8),
            msa_f32=msa[:60],
            s3d_f32=np.ones((60, 6), dtype=np.float32),
            n_eff=10.0,
            cleavage_pos=0,
            presence_flags=0,
            primary_class=int(TopoProteinClass.GLOBULAR),
        )
        tagged = apply_synthetic_nterm_tag(sample_glob, rng, tag_seq=HIS6_TEV_TAG_SEQ)
        t_len = len(HIS6_TEV_TAG_SEQ)
        self.assertEqual(int(tagged.aa_u8.size), 60 + t_len)
        self.assertTrue(bool(np.all(tagged.label_mask_u16[:t_len] == (1 << int(CrfState.INSIDE)))))
        self.assertEqual(int(tagged.col_flags_u8[:t_len].max()), 0)
        self.assertEqual(float(tagged.s3d_f32[:t_len].max()), 0.0)

        # Benign mutation jitter strictly avoids cleavage ±5 aa and TM boundary ±2 aa!
        tm_sp_masks = np.full(100, ALPHA_LOOP_MASK, dtype=np.uint16)
        tm_sp_masks[:20] = 1 << int(CrfState.SEC_SPI)
        tm_sp_masks[40:60] = ALPHA_TM_MASK
        sample_tm = RawProteinSample(
            aa_u8=np.full(100, AA_A, dtype=np.uint8),
            label_mask_u16=tm_sp_masks,
            col_flags_u8=np.zeros(100, dtype=np.uint8),
            msa_f32=msa[:100],
            s3d_f32=np.zeros((100, 6), dtype=np.float32),
            n_eff=1.0,
            cleavage_pos=20,
            presence_flags=int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_ALPHA_TM | PresenceFlags.HAS_EXACT_CLEAVAGE),
            primary_class=int(TopoProteinClass.ALPHA_TM),
        )
        for trial in range(20):
            mut = apply_benign_mutation_jitter(
                sample_tm, np.random.default_rng(1000 + trial), rate_min=0.05, rate_max=0.10
            )
            # Protected: pos 0, cleavage 19 ± 5 => [14..25), TM boundaries 40 ± 2 => [38..43) & 60 ± 2 => [58..63)
            self.assertTrue(bool(np.all(mut.aa_u8[14:25] == AA_A)))
            self.assertTrue(bool(np.all(mut.aa_u8[38:43] == AA_A)))
            self.assertTrue(bool(np.all(mut.aa_u8[58:63] == AA_A)))


class TestModelsLupiMetricsAndEnsembleV4(unittest.TestCase):
    def test_conv_bigru_budget_padding_invariance_and_zero_flop_lupi_heads(self) -> None:
        g23 = CrfGrammar.latent23()
        m_no_lupi = build_model(
            ArchKind.CONV_BIGRU,
            g23,
            in_channels=FEATURE_DIM_V4,
            dropout=0.0,
            use_lupi_aux_heads=False,
        )
        m_lupi = build_model(
            ArchKind.CONV_BIGRU,
            g23,
            in_channels=FEATURE_DIM_V4,
            dropout=0.0,
            use_lupi_aux_heads=True,
            use_aux_cleavage_head=True,
        )
        # Param budget ~530k, and LUPI + aux cleavage add 0 inference params & 0 inference FLOPs!
        inf_p_no = count_inference_parameters(m_no_lupi)
        inf_p_yes = count_inference_parameters(m_lupi)
        self.assertEqual(inf_p_no, inf_p_yes)
        self.assertGreater(inf_p_no, 480_000)
        self.assertLess(inf_p_no, 580_000)
        self.assertGreater(count_parameters(m_lupi), inf_p_yes)

        b_no = compute_model_flops_and_budget(m_no_lupi, seq_len=400)
        b_yes = compute_model_flops_and_budget(m_lupi, seq_len=400)
        self.assertAlmostEqual(b_no.mflops_k1, b_yes.mflops_k1, places=6)

        # Strict padding invariance (< 1e-5)
        m_lupi.eval()
        x_short = torch.randn(1, 32, FEATURE_DIM_V4)
        x_pad = torch.full((1, 96, FEATURE_DIM_V4), 77.7)
        x_pad[:, :32, :] = x_short
        len_t = torch.tensor([32], dtype=torch.int64)
        with torch.no_grad():
            e_short = m_lupi.emit(x_short, len_t)
            e_pad = m_lupi.emit(x_pad, len_t)[:, :32, :]
            self.assertLess(float((e_short - e_pad).abs().max().item()), 1.0e-5)

        # LUPI aux loss masked strictly on dropped-3D residues
        m_lupi.train()
        x_b = torch.randn(2, 24, FEATURE_DIM_V4)
        lens_b = torch.tensor([24, 20], dtype=torch.int64)
        _, _, lupi_out = m_lupi.emit_with_all_aux(x_b, lens_b)
        assert lupi_out is not None
        dssp_t = torch.zeros((2, 24), dtype=torch.long)
        hse_t = torch.full((2, 24), 0.4, dtype=torch.float32)
        s3di_t = torch.full((2, 24), 7, dtype=torch.long)
        w_t = torch.tensor([1.0, 1.0], dtype=torch.float32)

        # All-False lupi_mask -> exact 0.0 loss
        loss_zero = compute_lupi_aux_loss(
            lupi_out, dssp_t, hse_t, s3di_t, torch.zeros((2, 24), dtype=torch.bool), w_t
        )
        self.assertEqual(float(loss_zero.item()), 0.0)

        # Active mask on row 0 -> positive finite loss & finite backward
        mask_active = torch.zeros((2, 24), dtype=torch.bool)
        mask_active[0, :15] = True
        loss_lupi = compute_lupi_aux_loss(lupi_out, dssp_t, hse_t, s3di_t, mask_active, w_t)
        self.assertGreater(float(loss_lupi.item()), 0.0)
        loss_lupi.backward()  # type: ignore[no-untyped-call]

        # Multi-scale stem (k=3 + k=9) on A1-V2
        m_a1v2_ms = build_model(
            ArchKind.A1_V2,
            g23,
            in_channels=FEATURE_DIM_V4,
            dropout=0.0,
            use_multiscale_stem=True,
        )
        b_ms = compute_model_flops_and_budget(m_a1v2_ms, seq_len=400)
        self.assertGreater(b_ms.mflops_k1, 0.0)

    def test_wt_spase_i_false_block_rate_and_cleavage_pm1(self) -> None:
        # 20-aa Sec/SPI with valid AxA (A at -3 [idx 17], A at -1 [idx 19]) -> NOT blocked.
        aa_ok = np.full(30, AA_L, dtype=np.uint8)
        aa_ok[17] = AA_A
        aa_ok[19] = AA_S
        self.assertFalse(is_wt_spase_i_blocked(aa_ok, 20))

        # Forbidden R at -1 or P at -3 -> blocked!
        aa_bad_p1 = aa_ok.copy()
        aa_bad_p1[19] = AA_R
        self.assertTrue(is_wt_spase_i_blocked(aa_bad_p1, 20))
        aa_bad_p3 = aa_ok.copy()
        aa_bad_p3[17] = AA_P
        self.assertTrue(is_wt_spase_i_blocked(aa_bad_p3, 20))
        # Short cleavage < 15 -> False matching pvault-core.
        self.assertFalse(is_wt_spase_i_blocked(aa_bad_p1, 14))

        # Verify evaluate_predictions aggregates cleavage_site_exact_match, pm1_match, wt_spase_i_false_block_rate.
        masks_sp = np.full(30, 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        masks_sp[:20] = 1 << int(CrfState.SEC_SPI)
        ref1 = ProteinIndexRef(
            0, 0, 30, int(TopoProteinClass.SEC_SPI), int(LabelSourceTier.GOLD_269),
            1, 0, int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE), 20, 1, (1, 1),
        )
        ref2 = ProteinIndexRef(
            0, 1, 30, int(TopoProteinClass.SEC_SPI), int(LabelSourceTier.GOLD_269),
            1, 0, int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE), 20, 2, (1, 2),
        )
        # Sample 1: exact match at 20, clean AxA -> not blocked
        # Sample 2: off by 1 (pred 19), aa_bad_p1 with P at 17 (-3 of 19 is idx 16 -> set P at 16)
        aa_bad2 = np.full(30, AA_G, dtype=np.uint8)
        aa_bad2[16] = AA_P  # -3 of pos 19
        res = evaluate_predictions(
            [
                EvaluatedSample(ref=ref1, label_masks=masks_sp, pred_path=[int(CrfState.SEC_SPI)] * 20 + [int(CrfState.OUTSIDE)] * 10, aa_u8=aa_ok),
                EvaluatedSample(ref=ref2, label_masks=masks_sp, pred_path=[int(CrfState.SEC_SPI)] * 19 + [int(CrfState.OUTSIDE)] * 11, aa_u8=aa_bad2),
            ],
            CrfGrammar.canonical(),
        )
        self.assertAlmostEqual(res["cleavage_site_exact_match"], 0.5, places=5)
        self.assertAlmostEqual(res["cleavage_site_pm1_match"], 1.0, places=5)
        self.assertAlmostEqual(res["wt_spase_i_false_block_rate"], 0.5, places=5)
        self.assertEqual(res["wt_spase_i_checked"], 2)
        self.assertEqual(res["wt_spase_i_blocked"], 1)

    def test_end_to_end_arm3_train_fold0_probes_and_5fold_untouched_oof_plus_heldout_k5_cal(self) -> None:
        # Build a 10-protein 5-fold PVTSHD03 corpus including a clamped <4 aa membrane+SP record
        # AND a disjoint 4-protein held-out calibration PVTSHD03 corpus!
        seq_len = 40
        col_flags = np.full(
            seq_len,
            int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL | (7 << STATE_3DI_FLAG_SHIFT)),
            dtype=np.uint8,
        )
        m_sp = np.full(seq_len, 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        m_sp[:18] = 1 << int(CrfState.SEC_SPI)
        m_clamped_tm = np.full(seq_len, ALPHA_LOOP_MASK, dtype=np.uint16)
        m_clamped_tm[:2] = 1 << int(CrfState.SEC_SPI)  # clamped < min_chain_len=4!
        m_clamped_tm[2:20] = ALPHA_TM_MASK

        specs = []
        for i in range(10):
            if i == 0:
                specs.append(
                    {
                        "acc": "CLAMP_TM",
                        "seq_len": seq_len,
                        "seq_hash64": 70_000 + i,
                        "cluster_id": 7000 + i,
                        "primary_class": TopoProteinClass.ALPHA_TM,
                        "label_tier": LabelSourceTier.GOLD_MEMPROTMD,
                        "lineage_tax6": LineageTax6.EUK_NON_PLASTID,
                        "cleavage_pos": 18,
                        "presence_flags": int(
                            PresenceFlags.HAS_ALPHA_TM
                            | PresenceFlags.HAS_SEC_SPI
                            | PresenceFlags.HAS_EXACT_CLEAVAGE
                            | PresenceFlags.HAS_MEMPROTMD_LABEL
                        ),
                        "label_masks": m_clamped_tm,
                        "col_flags_u8": col_flags,
                        "cv_fold": i % 5,
                    }
                )
            elif i % 2 == 0:
                specs.append(
                    {
                        "acc": f"SP_{i}",
                        "seq_len": seq_len,
                        "seq_hash64": 70_000 + i,
                        "cluster_id": 7000 + i,
                        "primary_class": TopoProteinClass.SEC_SPI,
                        "label_tier": LabelSourceTier.GOLD_269,
                        "lineage_tax6": LineageTax6.EUK_NON_PLASTID,
                        "cleavage_pos": 18,
                        "presence_flags": int(
                            PresenceFlags.HAS_SEC_SPI
                            | PresenceFlags.HAS_EXACT_CLEAVAGE
                            | PresenceFlags.HAS_GOLD269_CLEAVAGE
                        ),
                        "label_masks": m_sp,
                        "col_flags_u8": col_flags,
                        "cv_fold": i % 5,
                    }
                )
            else:
                specs.append(
                    {
                        "acc": f"GLOB_{i}",
                        "seq_len": seq_len,
                        "seq_hash64": 70_000 + i,
                        "cluster_id": 7000 + i,
                        "primary_class": TopoProteinClass.GLOBULAR,
                        "label_tier": LabelSourceTier.GOLD_269,
                        "lineage_tax6": LineageTax6.BAC_GRAM_NEG,
                        "col_flags_u8": col_flags,
                        "cv_fold": i % 5,
                    }
                )

        cal_specs = [
            {
                "acc": f"CAL_{j}",
                "seq_len": seq_len,
                "seq_hash64": 99_000 + j,
                "cluster_id": 9900 + j,
                "primary_class": TopoProteinClass.SEC_SPI if j % 2 == 0 else TopoProteinClass.GLOBULAR,
                "label_tier": LabelSourceTier.GOLD_269,
                "lineage_tax6": LineageTax6.EUK_NON_PLASTID,
                "cleavage_pos": 18 if j % 2 == 0 else 0,
                "presence_flags": int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE) if j % 2 == 0 else 0,
                "label_masks": m_sp if j % 2 == 0 else None,
                "col_flags_u8": col_flags,
                "cv_fold": 0,
            }
            for j in range(4)
        ]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shards_dir = tmp / "shards_v3"
            cal_dir = tmp / "shards_cal"
            _write_synthetic_shard_dir(
                shards_dir,
                specs,
                format_magic=PVTSHD_V3_MAGIC,
                format_version=PVTSHD_V3_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V3,
            )
            _write_synthetic_shard_dir(
                cal_dir,
                cal_specs,
                format_magic=PVTSHD_V3_MAGIC,
                format_version=PVTSHD_V3_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V3,
            )

            # 1. Smoke train Arm 3 (ConvBiGRU + 79-ch + 23-state Latent-CS + LUPI aux + v4 augment)
            arm3_dir = tmp / "arm3_f0"
            cfg_arm3 = TrainConfig(
                arch=ArchKind.CONV_BIGRU,
                val_fold=0,
                max_epochs=1,
                min_epochs=1,
                threads=2,
                use_bf16=False,
                feature_config=FeatureConfig(
                    use_slab_channels=False,
                    use_biophys_1d=True,
                    use_lineage_tax6=True,
                    use_continuous_neff=True,
                ),
                use_latent_cs_crf=True,
                use_multiscale_stem=True,
                aux_cleavage_weight=0.05,
                lupi_aux_weight=0.15,
                min_tm_duration_aa=10,
                sampler=SamplerConfig(epoch_samples=4),
                modality_dropout=ModalityDropoutConfig(p_drop_3d=0.5, p_drop_msa=0.3),
                augment=V4_TRAIN_AUGMENT_CONFIG,
            )
            summary3 = train_candidate(
                shards_dir, arm3_dir, cfg_arm3, verify_sha256=True, recompute_transitive_folds=False
            )
            self.assertEqual(summary3["in_channels"], FEATURE_DIM_V4)
            self.assertTrue(summary3["use_latent_cs_crf"])
            self.assertTrue(summary3["use_lupi_aux_heads"])

            # 2. Evaluate Fold-0 checkpoint -> triggers Fold-0 shallow-MSA flip & His6-TEV tag FPR probes!
            ev3 = evaluate_checkpoint_full(
                arm3_dir / "best.pt",
                shards_dir,
                val_fold=0,
                threads=2,
                eval_int8=False,
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            self.assertTrue(ev3["use_latent_cs_crf"])
            self.assertIsNotNone(ev3["fold0_shallow_msa_probe"])
            self.assertIsNotNone(ev3["fold0_his6_tev_tag_fpr_probe"])
            assert ev3["fold0_shallow_msa_probe"] is not None
            assert ev3["fold0_his6_tev_tag_fpr_probe"] is not None
            self.assertEqual(set(ev3["fold0_shallow_msa_probe"]["by_depth"].keys()), {"N=2", "N=3", "N=5"})
            self.assertEqual(ev3["fold0_his6_tev_tag_fpr_probe"]["n_globular"], 1)

            # 3. 5-fold OOF with 23-state ConvBiGRU checkpoints (including clamped TM on Fold 0!):
            #    - Verify untouched Folds 1-4 reported separately
            #    - Verify held-out K=5 averaged-logit calibration via --cal-shards-dir
            #    - Verify fail-closed rejection when cal_shards_dir overlaps training corpus!
            g23 = CrfGrammar.latent23()
            ckpts: list[Path] = []
            loaded_f0, raw_f0 = load_checkpoint(arm3_dir / "best.pt")
            for f in range(5):
                cp = tmp / f"conv_f{f}.pt"
                payload = dict(raw_f0)
                payload["config"] = dict(raw_f0["config"], val_fold=f)
                torch.save(payload, cp)
                ckpts.append(cp)

            oof_no_cal = evaluate_5fold_oof(
                ckpts, shards_dir, threads=2, verify_sha256=True, recompute_transitive_folds=False
            )
            self.assertEqual(oof_no_cal["arch"], ArchKind.CONV_BIGRU.value)
            self.assertTrue(oof_no_cal["use_latent_cs_crf"])
            self.assertEqual(oof_no_cal["calibration_mode"], "oof_single_member_no_heldout_cal_split")
            self.assertEqual(oof_no_cal["untouched_folds_1_to_4_regimes"]["1D-only"]["all"]["n_proteins"], 8)
            self.assertEqual(oof_no_cal["pooled_regimes"]["1D-only"]["all"]["n_proteins"], 10)

            oof_with_cal = evaluate_5fold_oof(
                ckpts,
                shards_dir,
                cal_shards_dir=cal_dir,
                threads=2,
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            self.assertEqual(oof_with_cal["calibration_mode"], "heldout_k5_averaged_ensemble")
            self.assertEqual(len(oof_with_cal["temperatures_f32"]), 4)

            # Passing overlapping shards_dir as cal_shards_dir MUST fail closed!
            with self.assertRaises(ValueError):
                evaluate_5fold_oof(
                    ckpts,
                    shards_dir,
                    cal_shards_dir=shards_dir,
                    threads=2,
                    verify_sha256=True,
                    recompute_transitive_folds=False,
                )

            # Direct fit_ensemble_temperature_on_averaged_logits sanity check on unseen cal_dir.
            with TopoShardCorpus(cal_dir, verify_sha256=True) as cal_corp:
                res_k5 = fit_ensemble_temperature_on_averaged_logits(
                    [loaded_f0, loaded_f0],
                    cal_corp,
                    cal_corp.refs,
                    regime=ModalityRegime.SEQ_1D_ONLY,
                    feature_cfg=cfg_arm3.feature_config,
                )
                self.assertGreaterEqual(res_k5.temperature, 0.5)
                self.assertLessEqual(res_k5.temperature, 4.0)
                self.assertLessEqual(res_k5.crf_nll_post_cal, res_k5.crf_nll_pre_t1 + 1.0e-5)

            # Also verify Arm 0 control (59-ch, 13-state, continuous N_eff) trains cleanly on PVTSHD03!
            arm0_dir = tmp / "arm0_f0"
            cfg_arm0 = TrainConfig(
                arch=ArchKind.A1,
                val_fold=0,
                max_epochs=1,
                min_epochs=1,
                threads=2,
                use_bf16=False,
                feature_config=FeatureConfig(
                    use_slab_channels=False,
                    use_biophys_1d=False,
                    use_lineage_tax6=False,
                    use_continuous_neff=True,
                ),
                use_latent_cs_crf=False,
                aux_cleavage_weight=0.05,
                lupi_aux_weight=0.0,
                min_tm_duration_aa=10,
                sampler=SamplerConfig(epoch_samples=4),
                augment=AugmentConfig(),
            )
            summary0 = train_candidate(
                shards_dir, arm0_dir, cfg_arm0, verify_sha256=True, recompute_transitive_folds=False
            )
            self.assertEqual(summary0["in_channels"], FEATURE_DIM_V1)
            self.assertFalse(summary0["use_latent_cs_crf"])
            self.assertEqual(g23.num_states, NUM_LATENT_CRF_STATES)


    def test_mature_crop_cleaves_sorting_precursor_and_allows_outside_tag(self) -> None:
        """Verifies paired uncleaved vs. cleaved mature Sec/SPI cropping + OUTSIDE synthetic tagging."""
        from topo_train.augment import (
            RawProteinSample,
            apply_mature_core_crop,
            apply_synthetic_nterm_tag,
        )
        from topo_train.constants import ALL_SORTING_PRESENCE_FLAGS

        seq_len = 120
        cleave_pos = 22
        aa = np.full((seq_len,), 3, dtype=np.uint8)  # E (non-Met)
        aa[0] = 10  # M
        masks = np.full((seq_len,), 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        masks[:cleave_pos] = np.uint16(1 << int(CrfState.SEC_SPI))
        flags = np.full((seq_len,), int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL), dtype=np.uint8)
        msa = np.zeros((seq_len, 22), dtype=np.float32)
        s3d = np.zeros((seq_len, 6), dtype=np.float32)
        sample = RawProteinSample(
            aa_u8=aa,
            label_mask_u16=masks,
            col_flags_u8=flags,
            msa_f32=msa,
            s3d_f32=s3d,
            n_eff=30.0,
            cleavage_pos=cleave_pos,
            presence_flags=int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE),
            primary_class=int(TopoProteinClass.SEC_SPI),
        )
        rng = np.random.default_rng(7)
        cleaved = apply_mature_core_crop(sample, rng, min_len=40)
        self.assertEqual(cleaved.primary_class, int(TopoProteinClass.GLOBULAR))
        self.assertEqual(cleaved.cleavage_pos, 0)
        self.assertEqual(cleaved.presence_flags & int(ALL_SORTING_PRESENCE_FLAGS), 0)
        self.assertFalse(bool(np.any((cleaved.label_mask_u16 & np.uint16(ALL_SORTING_MASK)) != 0)))
        self.assertTrue(bool(np.all(cleaved.label_mask_u16 == (1 << int(CrfState.OUTSIDE)))))

        tagged = apply_synthetic_nterm_tag(cleaved, rng, tag_seq="MGSSHHHHHHENLYFQG")
        self.assertEqual(int(tagged.aa_u8.size), int(cleaved.aa_u8.size) + 17)
        self.assertTrue(bool(np.all(tagged.label_mask_u16[:17] == (1 << int(CrfState.OUTSIDE)))))
        self.assertTrue(bool(np.all(tagged.col_flags_u8[:17] == 0)))

    def test_epoch1_profiler_emits_atomic_trace_summary_and_flame_stacks(self) -> None:
        """Verifies --profile emits trace.json.gz, summary.txt, and CPU flame stacks cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            shards_dir = tmp_p / "shards"
            out_dir = tmp_p / "prof_run"
            seq_len = 60
            m_sp = [1 << int(CrfState.OUTSIDE)] * seq_len
            for i in range(18):
                m_sp[i] = 1 << int(CrfState.SEC_SPI)
            col_flags = [
                int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL) | (5 << 2)
            ] * seq_len
            specs = [
                {
                    "acc": f"PROF{j:04d}",
                    "seq_len": seq_len,
                    "seq_hash64": 88_000 + j,
                    "cluster_id": 8800 + j,
                    "primary_class": TopoProteinClass.SEC_SPI if j % 2 == 0 else TopoProteinClass.GLOBULAR,
                    "label_tier": LabelSourceTier.GOLD_269,
                    "lineage_tax6": LineageTax6.EUK_NON_PLASTID,
                    "cleavage_pos": 18 if j % 2 == 0 else 0,
                    "presence_flags": int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE)
                    if j % 2 == 0
                    else 0,
                    "label_masks": m_sp if j % 2 == 0 else None,
                    "col_flags_u8": col_flags,
                    "cv_fold": 0 if j < 2 else 1,
                }
                for j in range(6)
            ]
            _write_synthetic_shard_dir(
                shards_dir,
                specs,
                format_magic=PVTSHD_V3_MAGIC,
                format_version=PVTSHD_V3_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V3,
            )
            cfg = TrainConfig(
                arch=ArchKind.A1,
                val_fold=0,
                max_epochs=1,
                min_epochs=1,
                warmup_epochs=0,
                patience=1,
                threads=1,
                use_bf16=False,
                feature_config=FeatureConfig(
                    use_slab_channels=False,
                    use_biophys_1d=True,
                    use_lineage_tax6=True,
                ),
                use_latent_cs_crf=True,
                use_multiscale_stem=True,
                lupi_aux_weight=0.15,
                profile_steps=2,
                sampler=SamplerConfig(epoch_samples=4),
                augment=AugmentConfig(),
            )
            train_candidate(
                shards_dir, out_dir, cfg, verify_sha256=True, recompute_transitive_folds=False
            )
            self.assertTrue((out_dir / "profile_trace.json.gz").is_file())
            summary_txt = (out_dir / "profile_summary.txt").read_text(encoding="utf-8")
            self.assertIn("topo/collate", summary_txt)
            self.assertIn("topo/crf_loss", summary_txt)
            self.assertTrue((out_dir / "profile_flame_cpu.stacks").is_file())


if __name__ == "__main__":
    unittest.main()
